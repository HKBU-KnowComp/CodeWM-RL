#!/usr/bin/env python3
"""Verifier-driven online GRPO (+ counterexample repair rollouts) for Factored Python world models.

Optimizes a LoRA SFT checkpoint directly against the exact deterministic sandbox
verifier (`codewm_rl.py_rl_reward`) on fresh procedural worlds (`proc-py-v1` +
`proc-py-v2`) and optional `coldstart`-only real environments (strictly disjoint
from `dev14`, `rl`, and `test`).

Uses PEFT multi-adapter switching (`policy` fp32 trainable vs `ref` fp16 frozen)
on a single fp16 base model so exact SFT-anchored KL requires only ~85 MB extra VRAM,
and computes per-completion `logits_to_keep` GRPO gradients to stay within V100-32GB.

Example:
  python3.11 scripts/train_py_grpo.py \
      --init-adapter runs/v2/py_sft/v1/adapter \
      --out runs/v2/py_grpo/v1 \
      --family-set all --steps 200 --group-size 4 --repair-turn
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import torch.utils.checkpoint

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import general_py_probe as gp  # noqa: E402
from codewm_rl.diff_summary import summarize_transitions  # noqa: E402
from codewm_rl.factored_py import has_salient_outcome  # noqa: E402
from codewm_rl.gate import field_scales  # noqa: E402
from codewm_rl.plan_reward import PLAN_REWARD_VERSION, PlanScorer, apply_plan_reward, load_plan_refs  # noqa: E402
from codewm_rl.probe_envs import (  # noqa: E402
    BENCHMARKS,
    COLDSTART12_ENVS,
    LEARNABLE_GAME_TRAIN_ENVS,
    broad_training_pools,
    load_coldstart_minigrid_envs,
    probe_buffers,
    training_minigrid_envs,
)
from codewm_rl.proc_py_v2 import ALL_FAMILIES, FAMILIES_V2, generate_world_any  # noqa: E402
from codewm_rl.proc_py_worlds import FAMILIES as FAMILIES_V1, collect_world_episodes  # noqa: E402
from codewm_rl.py_rl_reward import (  # noqa: E402
    RL_REWARD_VERSION,
    OUTCOME_REWARD_MODES,
    STATE_REWARD_MODES,
    grpo_advantages,
    score_outcome_candidate,
    score_state_candidate,
)

GRPO_VERSION = "py-grpo-v5"
MINIGRID_NAV = ("0", "1", "2")
MINIGRID_INTERACT = ("3", "4", "5")


def _interaction_diagnostics(task: dict[str, Any], scored: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-group accuracy of StateModel candidates on real MiniGrid tasks.

    `interact_eff` is mean accuracy on pickup/drop/toggle transitions that change the
    state; `shortcut_rate` is the fraction of compiling candidates that get navigation
    right (>= 0.9) but no effective interaction right (no-op collapse).
    """
    if task["phase"] != "A" or "minigrid:" not in str(task["world_id"]):
        return {}
    effs: list[float] = []
    navs: list[float] = []
    shortcut = 0
    n_ok = 0
    for sc in scored:
        if not sc.get("compile_ok"):
            continue
        g = sc.get("per_group_match") or {}
        eff = [g[f"{a}|eff"] for a in MINIGRID_INTERACT if f"{a}|eff" in g]
        nav = [v for k, v in g.items() if k.split("|")[0] in MINIGRID_NAV]
        if not eff or not nav:
            continue
        n_ok += 1
        e = sum(eff) / len(eff)
        nv = sum(nav) / len(nav)
        effs.append(e)
        navs.append(nv)
        shortcut += int(nv >= 0.9 and max(eff) == 0.0)
    if not n_ok:
        return {}
    return {
        "interact_eff": round(sum(effs) / n_ok, 4),
        "nav_acc": round(sum(navs) / n_ok, 4),
        "shortcut_rate": round(shortcut / n_ok, 3),
    }


def _outcome_diagnostics(task: dict[str, Any], scored: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-stratum diagnostics for Phase B OutcomeModel candidates."""
    if task["phase"] != "B":
        return {}
    effs: list[float] = []
    blind = 0
    n_ok = 0
    for sc in scored:
        if not sc.get("compile_ok"):
            continue
        g = sc.get("per_outcome_group_match") or {}
        ev = [v for k, v in g.items() if k.startswith("event|")]
        if not ev:
            continue
        n_ok += 1
        effs.append(float(sc.get("effect_outcome_match", 0.0)))
        blind += int(max(ev) == 0.0)
    if not n_ok:
        return {}
    return {
        "outcome_eff": round(sum(effs) / n_ok, 4),
        "event_blind_rate": round(blind / n_ok, 3),
    }


def _apply_plan(scorer: PlanScorer | None, task: dict[str, Any], scored: list[dict[str, Any]], weight: float) -> dict[str, Any]:
    """Add the plannability term to Phase A rewards in place; return log fields."""
    if scorer is None or task["phase"] != "A" or not task.get("plan"):
        return {}
    t = time.time()
    scores = scorer.score(task, scored)
    apply_plan_reward(scored, scores, weight)
    vals = [s for s in scores if s is not None]
    if not vals:
        return {"plan_secs": round(time.time() - t, 1)}
    return {
        "plan_mean": round(sum(vals) / len(vals), 4),
        "plan_max": round(max(vals), 4),
        "plan_secs": round(time.time() - t, 1),
    }


FAMILIES_HARD = ("comp_grid", "dual_obj_grid", "encoded_state", "lang_mission", "cont_ode", "arcade_phys")
COLDSTART_SEED_OFFSETS = (0, 8, 16, 24, 32, 40, 48, 56, 64)


def _token_logprobs(model, full_ids: torch.Tensor, n_ans: int, chunk: int = 512) -> torch.Tensor:
    """Per-token log-probabilities for the last `n_ans` tokens.

    The frozen lm_head is applied in checkpointed chunks, so full-vocab fp32 logits never
    exist for the whole answer at once (needed for 9B students on 32 GB GPUs)."""
    inner = model.get_base_model()
    head = inner.lm_head
    inner.lm_head = torch.nn.Identity()
    try:
        h = model(input_ids=full_ids, logits_to_keep=n_ans + 1).logits[:, :-1]
    finally:
        inner.lm_head = head
    target = full_ids[:, -n_ans:]

    def _chunk_lp(hc: torch.Tensor, tc: torch.Tensor) -> torch.Tensor:
        return F.log_softmax(head(hc).float(), dim=-1).gather(-1, tc.unsqueeze(-1)).squeeze(-1)

    parts = []
    for s in range(0, n_ans, chunk):
        hc, tc = h[:, s : s + chunk], target[:, s : s + chunk]
        parts.append(
            torch.utils.checkpoint.checkpoint(_chunk_lp, hc, tc, use_reentrant=False)
            if torch.is_grad_enabled()
            else _chunk_lp(hc, tc)
        )
    return torch.cat(parts, dim=1).squeeze(0)


def _decode_gen(tok, ids: list[int], thinking: bool) -> str:
    if not thinking:
        return tok.decode(ids, skip_special_tokens=True)
    s = tok.decode(ids, skip_special_tokens=False)
    for sp in ("<|im_end|>", "<|endoftext|>", "<|im_start|>", "<|eot_id|>", "<|end_of_text|>", "<|eom_id|>"):
        s = s.replace(sp, "")
    return s


def _generate_group(
    model,
    tok,
    messages: list[dict],
    *,
    group_size: int,
    max_new: int,
    temperature: float,
    top_p: float,
    max_prompt_len: int,
    device: torch.device,
    gen_batch_size: int = 0,
    thinking: bool = False,
    think_budget: int = 0,
) -> tuple[list[int], list[list[int]], list[str], list[bool]] | None:
    """Sample `group_size` completions in parallel batches from the active policy adapter."""
    prompt_str = tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking
    )
    p_ids = tok(prompt_str, add_special_tokens=False)["input_ids"]
    if len(p_ids) > max_prompt_len:
        return None

    inp = torch.tensor([p_ids], dtype=torch.long, device=device)
    model.eval()
    model.config.use_cache = True
    ans_id_lists: list[list[int]] = []
    texts: list[str] = []
    truncs: list[bool] = []
    eos_id = tok.eos_token_id
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id
    bs = min(group_size, 3) if gen_batch_size <= 0 else min(group_size, gen_batch_size)
    end_think_id = tok.convert_tokens_to_ids("</think>") if (thinking and think_budget > 0) else None
    if end_think_id is not None and end_think_id < 0:
        end_think_id = None

    with torch.no_grad():
        if thinking and think_budget > 0 and end_think_id is not None:
            # Stage 1: bounded thinking up to `think_budget`, stopping at </think> or EOS.
            stage1_eos = [int(eos_id), int(end_think_id)] if eos_id is not None else [int(end_think_id)]
            close_suffix = tok.encode("\n</think>\n\n", add_special_tokens=False)
            nl_suffix = tok.encode("\n\n", add_special_tokens=False)
            think_seqs: list[tuple[list[int], bool]] = []
            rem = group_size
            while rem > 0:
                cur = min(bs, rem)
                while True:
                    try:
                        batch_inp = inp.expand(cur, -1).contiguous()
                        batch_mask = torch.ones((cur, len(p_ids)), dtype=torch.long, device=device)
                        out1 = model.generate(
                            input_ids=batch_inp,
                            attention_mask=batch_mask,
                            max_new_tokens=think_budget,
                            do_sample=True,
                            temperature=temperature,
                            top_p=top_p,
                            use_cache=True,
                            pad_token_id=pad_id,
                            eos_token_id=stage1_eos,
                        )
                        break
                    except torch.cuda.OutOfMemoryError:
                        if cur <= 1:
                            raise
                        torch.cuda.empty_cache()
                        cur = max(1, cur // 2)
                        bs = min(bs, cur)
                rem -= cur
                for row in out1:
                    raw_t = row[len(p_ids) :].tolist()
                    t_ids: list[int] = []
                    closed = False
                    for tid in raw_t:
                        tid = int(tid)
                        if eos_id is not None and tid == int(eos_id):
                            break
                        t_ids.append(tid)
                        if tid == int(end_think_id):
                            closed = True
                            break
                    t_ids = t_ids + (nl_suffix if closed else close_suffix)
                    think_seqs.append((t_ids, not closed))
                del out1
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            # Stage 2: generate Python code after </think> in left-padded mini-batches,
            # stopping as soon as every sequence closes its Python code fence or hits EOS.
            from transformers import StoppingCriteria, StoppingCriteriaList

            idx2 = 0
            while idx2 < len(think_seqs):
                cur2 = min(bs, len(think_seqs) - idx2)
                while True:
                    chunk = think_seqs[idx2 : idx2 + cur2]
                    prompts2 = [p_ids + t for t, _ in chunk]
                    max_p2 = max(len(x) for x in prompts2)
                    padded = []
                    masks = []
                    for x in prompts2:
                        pad_n = max_p2 - len(x)
                        padded.append([pad_id] * pad_n + x)
                        masks.append([0] * pad_n + [1] * len(x))
                    inp2 = torch.tensor(padded, dtype=torch.long, device=device)
                    mask2 = torch.tensor(masks, dtype=torch.long, device=device)

                    class _BatchCodeFenceStop(StoppingCriteria):
                        def __init__(self, start_len: int):
                            self.start_len = start_len

                        def __call__(self, input_ids, scores=None, **kwargs):
                            n_gen = int(input_ids.shape[1]) - self.start_len
                            if n_gen < 16 or (n_gen % 8 != 0):
                                return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
                            flags = []
                            for row in input_ids:
                                gen_ids = row[self.start_len :].tolist()
                                if eos_id is not None and int(eos_id) in gen_ids:
                                    flags.append(True)
                                    continue
                                raw = tok.decode(gen_ids, skip_special_tokens=False)
                                flags.append(gp._fence_closed_after_think(raw, thinking=False))
                            return torch.tensor(flags, dtype=torch.bool, device=input_ids.device)

                    try:
                        out2 = model.generate(
                            input_ids=inp2,
                            attention_mask=mask2,
                            max_new_tokens=max_new,
                            do_sample=True,
                            temperature=temperature,
                            top_p=top_p,
                            use_cache=True,
                            pad_token_id=pad_id,
                            eos_token_id=eos_id,
                            stopping_criteria=StoppingCriteriaList([_BatchCodeFenceStop(max_p2)]),
                        )
                        break
                    except torch.cuda.OutOfMemoryError:
                        if cur2 <= 1:
                            raise
                        torch.cuda.empty_cache()
                        cur2 = max(1, cur2 // 2)
                        bs = min(bs, cur2)

                for (t_ids, think_trunc), row in zip(chunk, out2):
                    raw_c = row[max_p2:].tolist()
                    c_ids: list[int] = []
                    hit_eos = False
                    for tid in raw_c:
                        c_ids.append(int(tid))
                        if eos_id is not None and int(tid) == int(eos_id):
                            hit_eos = True
                            break
                    if not c_ids:
                        c_ids = [int(eos_id)] if eos_id is not None else [0]
                    gen = t_ids + c_ids
                    code_txt = _decode_gen(tok, c_ids, thinking=True)
                    closed_fence = gp._fence_closed_after_think(code_txt, thinking=False)
                    truncated = think_trunc or ((len(c_ids) >= max_new) and not hit_eos and not closed_fence)
                    ans_id_lists.append(gen)
                    texts.append(_decode_gen(tok, gen, thinking=True))
                    truncs.append(bool(truncated))
                idx2 += cur2
                del out2
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            return p_ids, ans_id_lists, texts, truncs

        rem = group_size
        while rem > 0:
            cur = min(bs, rem)
            while True:
                try:
                    batch_inp = inp.expand(cur, -1).contiguous()
                    batch_mask = torch.ones((cur, len(p_ids)), dtype=torch.long, device=device)
                    out = model.generate(
                        input_ids=batch_inp,
                        attention_mask=batch_mask,
                        max_new_tokens=max_new,
                        do_sample=True,
                        temperature=temperature,
                        top_p=top_p,
                        use_cache=True,
                        pad_token_id=pad_id,
                        eos_token_id=eos_id,
                    )
                    break
                except torch.cuda.OutOfMemoryError:
                    if cur <= 1:
                        raise
                    torch.cuda.empty_cache()
                    cur = max(1, cur // 2)
                    bs = min(bs, cur)
            rem -= cur
            for row in out:
                raw_gen = row[len(p_ids) :].tolist()
                gen: list[int] = []
                hit_eos = False
                for tid in raw_gen:
                    gen.append(int(tid))
                    if eos_id is not None and int(tid) == int(eos_id):
                        hit_eos = True
                        break
                if not gen:
                    gen = [int(eos_id)] if eos_id is not None else [0]
                truncated = (len(gen) >= max_new) and not hit_eos
                ans_id_lists.append(gen)
                texts.append(_decode_gen(tok, gen, thinking=thinking))
                truncs.append(bool(truncated))
            del out
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return p_ids, ans_id_lists, texts, truncs


def _grpo_update(model, opt, params: list[torch.nn.Parameter], *args: Any, **kwargs: Any) -> dict[str, float]:
    """`_grpo_update_impl`, but a CUDA OOM drops this group's update instead of the run."""
    try:
        return _grpo_update_impl(model, opt, params, *args, **kwargs)
    except torch.cuda.OutOfMemoryError:
        opt.zero_grad(set_to_none=True)
        model.set_adapter("policy")
        model.train()
        torch.cuda.empty_cache()
        print("[grpo] OOM in update; group skipped", flush=True)
        return {"updated": 0.0, "loss": 0.0, "kl": 0.0, "oom": 1.0}


def _grpo_update_impl(
    model,
    opt,
    params: list[torch.nn.Parameter],
    p_ids: list[int],
    ans_id_lists: list[list[int]],
    advs: list[float],
    *,
    clip_eps: float,
    kl_beta: float,
    mu_steps: int,
    max_total_len: int,
    device: torch.device,
    has_ref_adapter: bool = True,
) -> dict[str, float]:
    """Run memory-safe clipped GRPO + Schulman KL update over one prompt group."""
    active = [
        (a_ids, adv)
        for a_ids, adv in zip(ans_id_lists, advs)
        if a_ids and (len(p_ids) + len(a_ids) <= max_total_len) and abs(adv) > 1e-6
    ]
    if not active:
        return {"updated": 0.0, "loss": 0.0, "kl": 0.0}

    # Precompute old policy and frozen reference log-probs under no_grad
    model.eval()
    model.config.use_cache = False
    old_lps: list[torch.Tensor] = []
    ref_lps: list[torch.Tensor] = []
    with torch.no_grad():
        model.set_adapter("policy")
        for a_ids, _ in active:
            full = torch.tensor([p_ids + a_ids], dtype=torch.long, device=device)
            old_lps.append(_token_logprobs(model, full, len(a_ids)).detach())
        if has_ref_adapter:
            model.set_adapter("ref")
            for a_ids, _ in active:
                full = torch.tensor([p_ids + a_ids], dtype=torch.long, device=device)
                ref_lps.append(_token_logprobs(model, full, len(a_ids)).detach())
        else:
            with model.disable_adapter():
                for a_ids, _ in active:
                    full = torch.tensor([p_ids + a_ids], dtype=torch.long, device=device)
                    ref_lps.append(_token_logprobs(model, full, len(a_ids)).detach())

    model.set_adapter("policy")
    model.train()
    model.config.use_cache = False

    last_loss = 0.0
    last_kl = 0.0
    scale = 1.0 / len(active)
    for _ in range(mu_steps):
        opt.zero_grad(set_to_none=True)
        tot_loss = 0.0
        tot_kl = 0.0
        for (a_ids, adv), old_lp, ref_lp in zip(active, old_lps, ref_lps):
            full = torch.tensor([p_ids + a_ids], dtype=torch.long, device=device)
            lp = _token_logprobs(model, full, len(a_ids))
            log_ratio = torch.clamp(lp - old_lp, -10.0, 10.0)
            ratio = torch.exp(log_ratio)
            adv_t = torch.tensor(adv, dtype=torch.float32, device=device)
            pg1 = ratio * adv_t
            pg2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t
            pg_loss = -torch.minimum(pg1, pg2).mean()

            # Unbiased non-negative Schulman KL estimator: exp(ref - cur) - (ref - cur) - 1
            kl_diff = torch.clamp(ref_lp - lp, -10.0, 10.0)
            kl = (torch.exp(kl_diff) - kl_diff - 1.0).mean()

            loss = (pg_loss + kl_beta * kl) * scale
            if not torch.isfinite(loss):
                opt.zero_grad(set_to_none=True)
                return {"updated": 0.0, "loss": 0.0, "kl": 0.0}
            loss.backward()
            tot_loss += float(loss.detach())
            tot_kl += float(kl.detach()) * scale

        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        last_loss = tot_loss
        last_kl = tot_kl

    del old_lps, ref_lps
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"updated": 1.0, "loss": round(last_loss, 6), "kl": round(last_kl, 6)}


def _sample_task(
    rng: random.Random,
    step_idx: int,
    fams: tuple[str, ...],
    *,
    seed_offset: int,
    episodes: int,
    steps: int,
    include_coldstart: bool,
    coldstart_prob: float,
    coldstart_envs: list[str],
    coldstart_both_phases: bool,
    coldstart_groups: list[list[str]] | None = None,
    randomize_coldstart_seeds: bool,
    gate_outcome_observability: bool,
    phase_a_only: bool,
    coldstart_cache: dict[tuple[str, int], dict[str, Any]],
    phase_b_only: bool = False,
    plan_refs: dict[str, str] | None = None,
    plan_rng: random.Random | None = None,
) -> dict[str, Any]:
    """Sample either a fresh unseen procedural world or a coldstart-only real world."""
    if include_coldstart and coldstart_envs and rng.random() < coldstart_prob:
        spec = rng.choice(rng.choice(coldstart_groups)) if coldstart_groups else rng.choice(coldstart_envs)
        off = rng.choice(COLDSTART_SEED_OFFSETS) if randomize_coldstart_seeds else 0
        key = (spec, off)
        if key not in coldstart_cache:
            if len(coldstart_cache) >= 96:
                coldstart_cache.pop(next(iter(coldstart_cache)))
            env, kind, fit, fresh, _, fresh_seeds = probe_buffers(spec, episodes=episodes, steps=80, seed_offset=off)
            scales = field_scales(fit) if kind == "cont" else None
            coldstart_cache[key] = {
                "world_id": f"real:{spec}@s{off}",
                "family": "real_coldstart",
                "kind": kind,
                "scales": scales,
                "fit": fit,
                "fresh": fresh,
                "has_salient_outcome": has_salient_outcome(fit, kind),
                "has_outcome_signal": has_salient_outcome(fit, kind, count_done=True),
                "summary": summarize_transitions(env, fit),
                "ref_state_code": None,
                "_env": env,
                "_spec": spec,
            }
        base_task = dict(coldstart_cache[key])
        if plan_refs and spec in plan_refs:
            import schema_code_wm_281 as schema

            _, plan_pool = schema.fit_fresh_seeds(spec)
            base_task["plan"] = {
                "mode": "success",
                "env": base_task["_env"],
                "ref_outcome_code": plan_refs[spec],
                "seeds": (plan_rng or random.Random(0)).sample(list(plan_pool), 3),
                "max_steps": 80,
            }
        if phase_b_only:
            phase = "B"
        elif phase_a_only or not coldstart_both_phases:
            phase = "A"
        else:
            phase = "A" if rng.random() < 0.5 else "B"
            if gate_outcome_observability and phase == "B" and not base_task["has_salient_outcome"]:
                phase = "A"
        base_task["phase"] = phase
        return base_task

    fam = fams[step_idx % len(fams)]
    phase = "B" if phase_b_only else ("A" if (phase_a_only or step_idx % 2 == 0) else "B")
    idx = seed_offset + step_idx
    w = generate_world_any(fam, idx, seed=seed_offset)
    fit = collect_world_episodes(w, list(range(episodes)), steps=w.env.get("max_steps", steps), rng_seed=idx)
    kind = w.env.get("state_kind", "disc")
    if gate_outcome_observability and phase == "B" and not has_salient_outcome(fit, kind, count_done=phase_b_only):
        for retry in range(1, 7):
            cand_idx = seed_offset + step_idx + retry * 1009
            w2 = generate_world_any(fam, cand_idx, seed=seed_offset)
            fit2 = collect_world_episodes(w2, list(range(episodes)), steps=w2.env.get("max_steps", steps), rng_seed=cand_idx)
            kind2 = w2.env.get("state_kind", "disc")
            if has_salient_outcome(fit2, kind2, count_done=phase_b_only):
                w, fit, kind = w2, fit2, kind2
                break
        else:
            if not phase_b_only:
                phase = "A"
    scales = field_scales(fit) if kind == "cont" else None
    fresh = collect_world_episodes(
        w, list(range(100, 100 + episodes)), steps=w.env.get("max_steps", steps), rng_seed=idx + 10000
    )
    return {
        "world_id": w.world_id,
        "family": fam,
        "phase": phase,
        "kind": kind,
        "scales": scales,
        "fit": fit,
        "fresh": fresh,
        "summary": summarize_transitions(w.env, fit),
        "ref_state_code": w.state_code,
        "plan": {
            "mode": "normalized",
            "env": w.env,
            "ref_state_code": w.state_code,
            "ref_outcome_code": w.outcome_code,
            "seeds": [101, 102, 103],
            "max_steps": w.env.get("max_steps", steps),
        },
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--base-model", default="Qwen/Qwen3.5-4B")
    p.add_argument("--init-adapter", type=Path, default=None, help="starting policy LoRA adapter dir (omit for fresh LoRA on base model)")
    p.add_argument("--ref-adapter", type=Path, default=None, help="frozen KL reference LoRA adapter (default: init-adapter or base model)")
    p.add_argument("--lora-r", type=int, default=32, help="LoRA rank when starting from the base model without --init-adapter")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--oos-reward", action="store_true", help="score GRPO rewards using min(T_fit, T_fresh) while keeping repair feedback on T_fit")
    p.add_argument("--thinking", action="store_true", help="enable model thinking (<think>...</think>) during GRPO rollouts")
    p.add_argument("--think-budget", type=int, default=0, help="if >0 with --thinking, cap thinking tokens and force </think> before code")
    p.add_argument("--family-set", choices=["v1", "v2", "hard", "all"], default="all")
    p.add_argument("--include-coldstart", action="store_true", help="mix coldstart-only real envs")
    p.add_argument(
        "--coldstart-pool",
        choices=["12", "all34", "hard24", "broad", "broad_mg"],
        default="12",
        help="broad = non-trivial coldstart+rl MiniGrid and held-out-disjoint games, sampled domain-balanced; "
        "broad_mg = the same MiniGrid plus the learnable discrete games, sampled uniformly per env",
    )
    p.add_argument("--coldstart-both-phases", action="store_true", help="train both Phase A and Phase B on real coldstart envs")
    p.add_argument("--randomize-coldstart-seeds", action="store_true", help="sample random 8-ep slices within coldstart seeds 0..79")
    p.add_argument("--coldstart-prob", type=float, default=0.2)
    p.add_argument("--cont-param-fit", action="store_true", help="enable T_fit AST float fitting for kind=='cont' Phase A")
    p.add_argument("--reward-mode", choices=STATE_REWARD_MODES, default="macro", help="dense term of the StateModel reward")
    p.add_argument(
        "--outcome-reward-mode",
        choices=OUTCOME_REWARD_MODES,
        default="uniform",
        help="dense term of the OutcomeModel reward",
    )
    p.add_argument(
        "--gate-outcome-observability",
        action="store_true",
        help="ensure Phase B tasks contain salient reward events in T_fit (resampling procedural seeds when needed)",
    )
    p.add_argument(
        "--phase-a-only",
        action="store_true",
        help="train GRPO exclusively on Phase A (StateModel) while preserving SFT Phase B via KL anchor",
    )
    p.add_argument(
        "--phase-b-only",
        action="store_true",
        help="train GRPO exclusively on Phase B (OutcomeModel), for a separate outcome adapter",
    )
    p.add_argument(
        "--plan-reward-weight",
        type=float,
        default=0.0,
        help="weight of the closed-loop plannability term added to the StateModel reward (0 = off)",
    )
    p.add_argument(
        "--plan-refs",
        type=Path,
        default=None,
        help="JSON of reference OutcomeModels for coldstart envs (scripts/build_plan_refs.py); procedural worlds use ground truth",
    )
    p.add_argument(
        "--plan-stream-prob",
        type=float,
        default=0.0,
        help="probability of drawing a StateModel task from the training envs that have a reference OutcomeModel",
    )
    p.add_argument("--plan-seeds", type=int, default=3, help="closed-loop training-split seeds per plannability score")
    p.add_argument("--plan-workers", type=int, default=6)
    p.add_argument("--plan-max-nodes", type=int, default=700)
    p.add_argument("--plan-max-depth", type=int, default=30)
    p.add_argument("--plan-max-steps", type=int, default=80)
    p.add_argument("--steps", type=int, default=160, help="max number of rollout prompts")
    p.add_argument("--target-updates", type=int, default=0, help="if >0, stop early after this many active GRPO updates")
    p.add_argument("--group-size", type=int, default=4, help="GRPO completions per prompt")
    p.add_argument("--gen-batch-size", type=int, default=0, help="parallel generation batch size (0 = full group_size)")
    p.add_argument("--repair-turn", action="store_true", help="run Turn-2 counterexample repair GRPO on imperfect rollouts")
    p.add_argument("--episodes", type=int, default=8)
    p.add_argument("--env-steps", type=int, default=60)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--kl-beta", type=float, default=0.02)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument(
        "--min-reward-spread",
        type=float,
        default=0.0,
        help="skip a group update when max-min reward is below this (0 = only skip zero-variance groups)",
    )
    p.add_argument("--mu-steps", type=int, default=1)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--max-new", type=int, default=1400)
    p.add_argument("--max-prompt-len", type=int, default=5600)
    p.add_argument("--max-total-len", type=int, default=7000)
    p.add_argument("--save-every", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--seed-offset", type=int, default=100000, help="world index offset disjoint from SFT")
    args = p.parse_args()
    if args.phase_a_only and args.phase_b_only:
        p.error("--phase-a-only and --phase-b-only are mutually exclusive")

    args.out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    from codewm_rl.student_load import LORA_TARGETS, load_student_model, prepare_student_kernels

    prepare_student_kernels()
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoProcessor

    proc = AutoProcessor.from_pretrained(args.base_model, trust_remote_code=True)
    tok = getattr(proc, "tokenizer", None) or proc

    base = load_student_model(args.base_model, device_map={"": 0} if torch.cuda.is_available() else None)
    base.gradient_checkpointing_enable()
    base.enable_input_require_grads()

    # Load trainable fp32 `policy` and optional frozen fp16 `ref`
    ref_adapter = args.ref_adapter if args.ref_adapter is not None else args.init_adapter
    has_ref_adapter = ref_adapter is not None
    if args.init_adapter is not None:
        model = PeftModel.from_pretrained(base, str(args.init_adapter), adapter_name="policy", is_trainable=True)
    else:
        lora = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_r * 2,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=LORA_TARGETS,
        )
        model = get_peft_model(base, lora, adapter_name="policy", autocast_adapter_dtype=True)
    if has_ref_adapter:
        model.load_adapter(str(ref_adapter), adapter_name="ref", is_trainable=False)
    model.set_adapter("policy")
    params: list[torch.nn.Parameter] = []
    for name, param in model.named_parameters():
        if "policy" in name and param.requires_grad:
            param.data = param.data.float()
            params.append(param)
        else:
            param.requires_grad = False
    coldstart_groups: list[list[str]] | None = None
    if args.coldstart_pool == "broad":
        coldstart_groups = list(broad_training_pools().values())
        coldstart_envs = [s for g in coldstart_groups for s in g]
    elif args.coldstart_pool == "broad_mg":
        coldstart_envs = broad_training_pools()["minigrid"] + list(LEARNABLE_GAME_TRAIN_ENVS)
    elif args.coldstart_pool == "all34":
        coldstart_envs = load_coldstart_minigrid_envs(deterministic_only=True, hard_only=False)
    elif args.coldstart_pool == "hard24":
        coldstart_envs = load_coldstart_minigrid_envs(deterministic_only=True, hard_only=True)
    else:
        coldstart_envs = list(COLDSTART12_ENVS)
    heldout = {s for name in ("dev14", "test16", "confirm6", "fresh10", "cwmb9") for s in BENCHMARKS[name]}
    train_envs = set(coldstart_envs) | set(training_minigrid_envs())
    plan_refs = {k: v for k, v in load_plan_refs(args.plan_refs).items() if k in train_envs}
    plan_stream = sorted(plan_refs) if args.plan_stream_prob > 0 else []
    leaked = sorted((set(coldstart_envs) | set(plan_stream)) & heldout)
    if leaked:
        raise SystemExit(f"training env pool overlaps held-out suites: {leaked}")
    plan_scorer = (
        PlanScorer(
            n_seeds=args.plan_seeds,
            max_steps=args.plan_max_steps,
            max_nodes=args.plan_max_nodes,
            max_depth=args.plan_max_depth,
            workers=args.plan_workers,
        )
        if args.plan_reward_weight > 0 or plan_stream
        else None
    )
    plan_rng = random.Random(10_007 + args.seed)
    if plan_scorer is not None or plan_stream:
        print(
            f"[grpo] plannability reward w={args.plan_reward_weight} real-env refs={len(plan_refs)} "
            f"stream p={args.plan_stream_prob} envs={plan_stream}",
            flush=True,
        )
    print(
        f"[grpo] init={args.init_adapter} ref={ref_adapter} trainable_params={sum(q.numel() for q in params):,} "
        f"coldstart={len(coldstart_envs)} (both_phases={args.coldstart_both_phases}) device={device}",
        flush=True,
    )

    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    fam_map = {"v1": FAMILIES_V1, "v2": FAMILIES_V2, "hard": FAMILIES_HARD, "all": ALL_FAMILIES}
    fams = fam_map[args.family_set]
    coldstart_cache: dict[tuple[str, int], dict[str, Any]] = {}
    log_rows: list[dict[str, Any]] = []
    active_t1 = 0
    active_t2 = 0
    t0 = time.time()

    for step in range(1, args.steps + 1):
        from_stream = bool(plan_stream) and rng.random() < args.plan_stream_prob
        task = _sample_task(
            rng,
            step - 1,
            fams,
            seed_offset=args.seed_offset,
            episodes=args.episodes,
            steps=args.env_steps,
            include_coldstart=args.include_coldstart or from_stream,
            coldstart_prob=1.0 if from_stream else args.coldstart_prob,
            coldstart_envs=plan_stream if from_stream else coldstart_envs,
            coldstart_both_phases=args.coldstart_both_phases and not from_stream,
            coldstart_groups=None if from_stream else coldstart_groups,
            randomize_coldstart_seeds=args.randomize_coldstart_seeds or from_stream,
            gate_outcome_observability=args.gate_outcome_observability,
            phase_a_only=args.phase_a_only or from_stream,
            coldstart_cache=coldstart_cache,
            phase_b_only=args.phase_b_only and not from_stream,
            plan_refs=plan_refs if plan_scorer is not None else None,
            plan_rng=plan_rng,
        )
        if from_stream:
            task["family"] = "plan_stream"
        phase = task["phase"]
        if phase == "A":
            msgs = [
                {"role": "system", "content": gp.STATE_SYSTEM},
                {"role": "user", "content": gp._build_phase_a_prompt(task["summary"], None, None)},
            ]
        else:
            msgs = [
                {"role": "system", "content": gp.OUTCOME_SYSTEM},
                {"role": "user", "content": gp._build_phase_b_prompt(task["summary"], task["ref_state_code"] or "", 1.0, None, None)},
            ]

        model.set_adapter("policy")
        gen1 = _generate_group(
            model,
            tok,
            msgs,
            group_size=args.group_size,
            max_new=args.max_new,
            temperature=args.temperature,
            top_p=args.top_p,
            max_prompt_len=args.max_prompt_len,
            device=device,
            gen_batch_size=args.gen_batch_size,
            thinking=args.thinking,
            think_budget=args.think_budget,
        )
        if gen1 is None:
            print(f"[grpo] step {step}: skipped (prompt>{args.max_prompt_len})", flush=True)
            continue
        p_ids, a_lists, texts, truncs = gen1

        fresh_buf = task["fresh"] if args.oos_reward else None
        scored1 = []
        for txt, tr in zip(texts, truncs):
            if phase == "A":
                scored1.append(
                    score_state_candidate(
                        txt,
                        task["fit"],
                        task["kind"],
                        task["scales"],
                        fresh=fresh_buf,
                        truncated=tr,
                        require_think_close=args.thinking,
                        cont_param_fit=args.cont_param_fit,
                        reward_mode=args.reward_mode,
                    )
                )
            else:
                scored1.append(
                    score_outcome_candidate(
                        task["ref_state_code"],
                        txt,
                        task["fit"],
                        task["kind"],
                        task["scales"],
                        fresh=fresh_buf,
                        truncated=tr,
                        require_think_close=args.thinking,
                        reward_mode=args.outcome_reward_mode,
                    )
                )
        plan1 = _apply_plan(plan_scorer, task, scored1, args.plan_reward_weight)
        rews1 = [s["reward"] for s in scored1]
        advs1 = grpo_advantages(rews1, min_spread=args.min_reward_spread)
        upd1 = _grpo_update(
            model,
            opt,
            params,
            p_ids,
            a_lists,
            advs1,
            clip_eps=args.clip_eps,
            kl_beta=args.kl_beta,
            mu_steps=args.mu_steps,
            max_total_len=args.max_total_len,
            device=device,
            has_ref_adapter=has_ref_adapter,
        )
        active_t1 += int(upd1["updated"] > 0)

        peak = torch.cuda.max_memory_allocated(device) / 2**30 if torch.cuda.is_available() else 0.0
        oos_diag: dict[str, Any] = {}
        if args.oos_reward:
            ok_s = [s for s in scored1 if s["compile_ok"] and s.get("fresh_match_basis") is not None]
            if ok_s:
                oos_diag["fit_basis"] = round(sum(s["fit_match_basis"] for s in ok_s) / len(ok_s), 4)
                oos_diag["fresh_basis"] = round(sum(s["fresh_match_basis"] for s in ok_s) / len(ok_s), 4)
        if args.thinking:
            oos_diag["think_close_rate"] = round(sum(1 for t in texts if "</think>" in t) / len(texts), 3)
        rec1 = {
            "step": step,
            "turn": 1,
            "world_id": task["world_id"],
            "family": task["family"],
            "phase": phase,
            "mean_r": round(sum(rews1) / len(rews1), 4),
            "max_r": round(max(rews1), 4),
            "exact_rate": round(sum(1 for s in scored1 if s["exact"]) / len(scored1), 3),
            "compile_rate": round(sum(1 for s in scored1 if s["compile_ok"]) / len(scored1), 3),
            "trunc_rate": round(sum(1 for t in truncs if t) / len(truncs), 3),
            **_interaction_diagnostics(task, scored1),
            **_outcome_diagnostics(task, scored1),
            **oos_diag,
            **plan1,
            **upd1,
            "peak_gib": round(peak, 2),
            "seconds": round(time.time() - t0, 1),
        }
        log_rows.append(rec1)
        print(
            f"step {step}/{args.steps} T1 {task['family']:14s} {phase} "
            f"r={rec1['mean_r']:.3f}/{rec1['max_r']:.3f} exact={rec1['exact_rate']:.2f} "
            f"comp={rec1['compile_rate']:.2f} upd={int(upd1['updated'])} tot_upd={active_t1+active_t2} "
            f"kl={upd1['kl']:.4f} peak={peak:.1f}G {rec1['seconds']}s",
            flush=True,
        )

        # Optional Turn-2 counterexample-repair GRPO rollout
        if args.repair_turn:
            imperfect = [
                s
                for s in scored1
                if s["compile_ok"] and not s["exact"] and s.get("fit_match_basis", 0.0) < 0.9999 and s["feedback"]
            ]
            if imperfect:
                seed_cand = max(imperfect, key=lambda x: x["reward"])
                prev_code = seed_cand["code"]
                prev_m = seed_cand["match_basis"]
                if phase == "A":
                    msgs2 = [
                        {"role": "system", "content": gp.STATE_SYSTEM},
                        {"role": "user", "content": gp._build_phase_a_prompt(task["summary"], prev_code, seed_cand["feedback"][:2400])},
                    ]
                else:
                    msgs2 = [
                        {"role": "system", "content": gp.OUTCOME_SYSTEM},
                        {
                            "role": "user",
                            "content": gp._build_phase_b_prompt(
                                task["summary"], task["ref_state_code"] or "", 1.0, prev_code, seed_cand["feedback"][:2400]
                            ),
                        },
                    ]
                model.set_adapter("policy")
                gen2 = _generate_group(
                    model,
                    tok,
                    msgs2,
                    group_size=args.group_size,
                    max_new=args.max_new,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    max_prompt_len=args.max_prompt_len,
                    device=device,
                    gen_batch_size=args.gen_batch_size,
                    thinking=args.thinking,
                    think_budget=args.think_budget,
                )
                if gen2 is not None:
                    p_ids2, a_lists2, texts2, truncs2 = gen2
                    scored2 = []
                    for txt, tr in zip(texts2, truncs2):
                        if phase == "A":
                            scored2.append(
                                score_state_candidate(
                                    txt,
                                    task["fit"],
                                    task["kind"],
                                    task["scales"],
                                    fresh=fresh_buf,
                                    truncated=tr,
                                    require_think_close=args.thinking,
                                    prev_code=prev_code,
                                    prev_match=prev_m,
                                    cont_param_fit=args.cont_param_fit,
                                    reward_mode=args.reward_mode,
                                )
                            )
                        else:
                            scored2.append(
                                score_outcome_candidate(
                                    task["ref_state_code"],
                                    txt,
                                    task["fit"],
                                    task["kind"],
                                    task["scales"],
                                    fresh=fresh_buf,
                                    truncated=tr,
                                    require_think_close=args.thinking,
                                    prev_code=prev_code,
                                    prev_match=prev_m,
                                    reward_mode=args.outcome_reward_mode,
                                )
                            )
                    plan2 = _apply_plan(plan_scorer, task, scored2, args.plan_reward_weight)
                    rews2 = [s["reward"] for s in scored2]
                    advs2 = grpo_advantages(rews2, min_spread=args.min_reward_spread)
                    upd2 = _grpo_update(
                        model,
                        opt,
                        params,
                        p_ids2,
                        a_lists2,
                        advs2,
                        clip_eps=args.clip_eps,
                        kl_beta=args.kl_beta,
                        mu_steps=args.mu_steps,
                        max_total_len=args.max_total_len,
                        device=device,
                        has_ref_adapter=has_ref_adapter,
                    )
                    active_t2 += int(upd2["updated"] > 0)
                    rec2 = {
                        "step": step,
                        "turn": 2,
                        "world_id": task["world_id"],
                        "family": task["family"],
                        "phase": phase,
                        "mean_r": round(sum(rews2) / len(rews2), 4),
                        "max_r": round(max(rews2), 4),
                        "exact_rate": round(sum(1 for s in scored2 if s["exact"]) / len(scored2), 3),
                        "copy_rate": round(sum(1 for s in scored2 if s["copied"]) / len(scored2), 3),
                        "mean_delta": round(sum(s["delta"] for s in scored2) / len(scored2), 4),
                        **_interaction_diagnostics(task, scored2),
                        **_outcome_diagnostics(task, scored2),
                        **plan2,
                        **upd2,
                        "seconds": round(time.time() - t0, 1),
                    }
                    log_rows.append(rec2)
                    print(
                        f"step {step}/{args.steps} T2 {task['family']:14s} {phase} "
                        f"r={rec2['mean_r']:.3f}/{rec2['max_r']:.3f} exact={rec2['exact_rate']:.2f} "
                        f"copy={rec2['copy_rate']:.2f} d={rec2['mean_delta']:+.3f} upd={int(upd2['updated'])} "
                        f"tot_upd={active_t1+active_t2}",
                        flush=True,
                    )

        if args.save_every and step % args.save_every == 0:
            ckpt = args.out / f"adapter_step{step}"
            model.save_pretrained(ckpt, selected_adapters=["policy"])
            sub = ckpt / "policy"
            if sub.exists() and (sub / "adapter_config.json").exists():
                for fp in sub.iterdir():
                    fp.rename(ckpt / fp.name)
                sub.rmdir()
            tok.save_pretrained(ckpt)
            (args.out / "train_log.jsonl").write_text("".join(json.dumps(x) + "\n" for x in log_rows))
            print(f"[grpo] saved checkpoint {ckpt}", flush=True)

        if args.target_updates > 0 and (active_t1 + active_t2) >= args.target_updates:
            print(f"[grpo] reached target_updates={args.target_updates} at step {step}; stopping.", flush=True)
            break

    final_dir = args.out / "adapter"
    model.save_pretrained(final_dir, selected_adapters=["policy"])
    sub = final_dir / "policy"
    if sub.exists() and (sub / "adapter_config.json").exists():
        for fp in sub.iterdir():
            fp.rename(final_dir / fp.name)
        sub.rmdir()
    tok.save_pretrained(final_dir)
    (args.out / "train_log.jsonl").write_text("".join(json.dumps(x) + "\n" for x in log_rows))
    t1_rows = [r for r in log_rows if r["turn"] == 1]
    t2_rows = [r for r in log_rows if r["turn"] == 2]
    summary = {
        "grpo_version": GRPO_VERSION,
        "reward_version": RL_REWARD_VERSION,
        "reward_mode": args.reward_mode,
        "outcome_reward_mode": args.outcome_reward_mode,
        "gate_outcome_observability": bool(args.gate_outcome_observability),
        "oos_reward": bool(args.oos_reward),
        "thinking": bool(args.thinking),
        "phase_a_only": bool(args.phase_a_only),
        "phase_b_only": bool(args.phase_b_only),
        "plan_reward_version": PLAN_REWARD_VERSION if plan_scorer is not None else None,
        "plan_reward_weight": args.plan_reward_weight,
        "plan_refs": str(args.plan_refs) if args.plan_refs else None,
        "plan_real_envs": len(plan_refs),
        "t1_plan_mean": (
            round(sum(r["plan_mean"] for r in t1_rows if "plan_mean" in r) / max(1, sum(1 for r in t1_rows if "plan_mean" in r)), 4)
            if plan_scorer is not None
            else None
        ),
        "seed": args.seed,
        "lr": args.lr,
        "kl_beta": args.kl_beta,
        "coldstart_prob": args.coldstart_prob,
        "init_adapter": str(args.init_adapter),
        "ref_adapter": str(ref_adapter),
        "family_set": args.family_set,
        "include_coldstart": args.include_coldstart,
        "coldstart_pool": args.coldstart_pool,
        "min_reward_spread": args.min_reward_spread,
        "coldstart_both_phases": args.coldstart_both_phases,
        "cont_param_fit": args.cont_param_fit,
        "steps": args.steps,
        "target_updates": args.target_updates,
        "group_size": args.group_size,
        "repair_turn": args.repair_turn,
        "t1_groups": len(t1_rows),
        "active_updates_t1": active_t1,
        "t1_mean_r": round(sum(r["mean_r"] for r in t1_rows) / max(1, len(t1_rows)), 4),
        "t1_exact_rate": round(sum(r["exact_rate"] for r in t1_rows) / max(1, len(t1_rows)), 4),
        "t2_groups": len(t2_rows),
        "active_updates_t2": active_t2,
        "active_updates_total": active_t1 + active_t2,
        "t2_mean_r": round(sum(r["mean_r"] for r in t2_rows) / max(1, len(t2_rows)), 4) if t2_rows else None,
        "t2_copy_rate": round(sum(r["copy_rate"] for r in t2_rows) / max(1, len(t2_rows)), 4) if t2_rows else None,
        "seconds": round(time.time() - t0, 1),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
