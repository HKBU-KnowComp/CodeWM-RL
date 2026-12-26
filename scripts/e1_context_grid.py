#!/usr/bin/env python3
"""E1: N x serialize-mode x repair-rounds grid.

Default suite is the 9 held-out 16-games plus the MiniGrid RL split.
`--lengths-only` records prompt tokens and skips the student, which is the
part of the grid that decides max-len. With a model, each cell is certify
on fresh transitions after 1 prompt or after up to 3 repair turns.

  python3.11 scripts/e1_context_grid.py --lengths-only
  python3.11 scripts/e1_context_grid.py --base-model Qwen/Qwen3.5-4B --limit 4
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from codewm_rl.constructor_task import adapter_rollout, all_envs, build_prompt, grade, rollout  # noqa: E402
from codewm_rl.gate import GATE_VERSION, certified as gate_certified  # noqa: E402
from codewm_rl.env_adapter import make  # noqa: E402
from codewm_rl.split_seeds import seed_halves  # noqa: E402

# HELD in constructor_task is the continuous physics set; the 16-game held-out
# list lives in build_game_corpus.
import build_game_corpus as gc  # noqa: E402


def token_len(text: str, tok) -> int:
    if tok is None:
        return max(1, (len(text) + 3) // 4)
    return len(tok.encode(text, add_special_tokens=False))


def game_tasks(limit, offset=0):
    envs = all_envs()
    names = [n for n in gc.HELD_GAMES if n in envs]
    names = names[offset:]
    return names[:limit] if limit else names


def minigrid_tasks(limit, offset=0):
    split = yaml.safe_load((REPO / "configs" / "split.yaml").read_text())
    names = list(split["splits"]["rl"]["minigrid"])
    names = names[offset:]
    return names[:limit] if limit else names


def transitions_for(kind, name, n_train, n_held, seed, split=None):
    """Fit and fresh traces use the two disjoint halves of one split's seed range.

    Held-out 16-games default to the test range. MiniGrid in this grid is the
    RL list, so it defaults to `rl`. `seed` only picks an index inside each half.
    """
    if split is None:
        split = "test" if kind == "game" and name in gc.HELD_GAMES else "rl"
    fit_seeds, fresh_seeds = seed_halves(split)
    i = int(seed) % len(fit_seeds)
    j = int(seed) % len(fresh_seeds)
    if kind == "game":
        env = all_envs()[name]
        train = rollout(env, np.random.default_rng(fit_seeds[i]), n_train)
        held = rollout(env, np.random.default_rng(fresh_seeds[j]), n_held)
        return env, train, held
    env = make("minigrid", name)
    train = adapter_rollout(env, fit_seeds, n_train, fit_seeds[i])
    held = adapter_rollout(env, fresh_seeds, n_held, fresh_seeds[j])
    return env, train, held


def load_student(base, adapter):
    from codewm_rl.student_load import DTYPE_NAME, load_student_model, prepare_student_kernels
    ref = prepare_student_kernels()
    print(f"student dtype={DTYPE_NAME} volta_reference={ref}", flush=True)
    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained(base, trust_remote_code=True)
    tok = getattr(proc, "tokenizer", None) or proc
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = load_student_model(base, device_map={"": 0})
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return tok, model


def generate(tok, model, msgs, max_new, temperature=0.0):
    import torch
    from codewm_rl.student_load import assert_text_decode, fence_stopping
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inp = tok(text, add_special_tokens=False, return_tensors="pt").to(model.device)
    plen = inp["input_ids"].shape[1]
    sampling = {"do_sample": True, "temperature": temperature, "top_p": 0.95} if temperature > 0 \
        else {"do_sample": False}
    with torch.no_grad():
        out = model.generate(
            **inp, max_new_tokens=max_new, pad_token_id=tok.eos_token_id,
            stopping_criteria=fence_stopping(tok, plen), **sampling,
        )
    new_ids = out[0][plen:]
    decoded = tok.decode(new_ids, skip_special_tokens=True)
    assert_text_decode(decoded)
    n_new = 0
    stop = {tok.eos_token_id, tok.pad_token_id}
    for tid in new_ids.tolist():
        n_new += 1
        if int(tid) in stop:
            break
    return decoded, n_new


def val_tasks():
    """MiniGrid `rl_val` plus the two 16-game validation games, all on RL seeds."""
    split = yaml.safe_load((REPO / "configs" / "split.yaml").read_text())["splits"]
    stochastic = set(yaml.safe_load((REPO / "configs" / "v2_flags.yaml").read_text())
                     ["stochastic"]["minigrid"])
    tasks = [("minigrid", n) for n in split["rl_val"]["minigrid"] if n not in stochastic]
    return tasks + [("game", "maze"), ("game", "pendulum")]


def run_v2(args) -> int:
    """v2 grid: fresh_eval sets, T_fit counterexamples, every turn recorded.

    Decoding is greedy, so the 1-turn cell is turn 1 of the 3-turn run.
    """
    from codewm_rl.fresh_eval import load_task, verdict
    from codewm_rl.gate import CEX_FORMAT
    from codewm_rl.student_load import DTYPE_NAME, fence_closed
    args.out.mkdir(parents=True, exist_ok=True)
    tasks = [tuple(e.split(":", 1)) for e in args.envs] if args.envs else val_tasks()
    split_of = {"minigrid": args.minigrid_split, "game": args.game_split}
    (args.out / "config.json").write_text(json.dumps({
        "command": " ".join(sys.argv), "args": {k: str(v) for k, v in vars(args).items()},
        "envs": [f"{s}:{n}" for s, n in tasks],
        "split": (f"minigrid seeds from {args.minigrid_split}, games from {args.game_split}, fit seed index {args.seed}"
                  if args.envs else "rl_val (MiniGrid) + maze, pendulum; rl seeds"),
        "state_version": "v2", "gate_version": GATE_VERSION, "cex_format": CEX_FORMAT,
        "spec": "off" if args.no_spec else "on",
        "param_fit": "on" if args.param_fit else "off",
        "fresh": "60 stratified of 300 (fresh_eval)", "counterexamples_from": "T_fit",
        "decoding": (f"best of {args.sample_k} at T={args.temperature}, picked by cert_fit"
                     if args.sample_k > 1 else "greedy"), "student_dtype": DTYPE_NAME, "volta_reference": True,
    }, indent=2) + "\n")
    tok, model = load_student(args.base_model, args.adapter)
    max_turns = max(args.repairs)
    grid_path = args.out / "grid.jsonl"
    done = set()
    if getattr(args, "done", None) and Path(args.done).is_file():
        for line in Path(args.done).read_text().splitlines():
            if not line.strip():
                continue
            prev = json.loads(line)
            if prev.get("turns"):
                done.add((prev["suite"], prev["env"], prev["n"], prev["mode"]))
    rows = []
    import torch
    with grid_path.open("w", encoding="utf-8") as fh:
        for suite, name in tasks:
            task = load_task(suite, name, split_of[suite], max(args.ns), seed=args.seed)
            for n in args.ns:
                for mode in args.modes:
                    if mode == "chain" and suite == "game":
                        continue
                    if getattr(args, "operating_point", False):
                        want = "full" if suite == "game" else "chain"
                        if mode != want:
                            continue
                    if (suite, name, n, mode) in done:
                        print(f"skip {suite}:{name} N={n} {mode}", flush=True)
                        continue
                    code, cex, turns = "", None, []
                    try:
                        for t in range(max_turns):
                            msgs = build_prompt(task["env"], task["fit"], spec=not args.no_spec, mode=mode, n=n,
                                                strategy="stratified", rng=np.random.default_rng(n),
                                                include_reward=True, code=code or None,
                                                counterexamples=cex)
                            if args.param_fit:
                                from codewm_rl.param_fit import PARAM_INSTRUCTION
                                msgs[-1]["content"] += "\n" + PARAM_INSTRUCTION
                            plen = len(tok.encode(msgs[0]["content"] + "\n" + msgs[1]["content"],
                                                  add_special_tokens=False))
                            cands = []
                            for _ in range(max(1, args.sample_k)):
                                c, nn = generate(tok, model, msgs, args.max_new,
                                                 args.temperature if args.sample_k > 1 else 0.0)
                                scored = c
                                if args.param_fit:
                                    from codewm_rl.param_fit import fit_params
                                    scored, _costs = fit_params(c, task["fit"], task["gate_kind"])
                                cands.append((verdict(scored, task), c, nn))
                            v, code, n_new = max(cands, key=lambda x: x[0]["cert_fit"])
                            turns.append({"turn": t + 1, "prompt_tokens": plen,
                                          "raw_head": code[:500], "raw_tail": code[-400:],
                                          "n_new_tokens": n_new, "fence_closed": fence_closed(code),
                                          "k_compiled": sum(x[0]["compile_ok"] for x in cands),
                                          **{k: v[k] for k in ("compile_ok", "cert_fit", "cert_fresh_strat",
                                                               "cert_fresh_uniform", "certified", "nontrivial")}})
                            if v["nontrivial"] or v["cert_fit"] >= 1.0:
                                break
                            cex = v["fit_counterexamples"] or None
                        row = {"suite": suite, "env": name, "n": n, "mode": mode,
                               "trivial": task["trivial"], "turns": turns,
                               "state_version": task["state_version"], "gate_version": GATE_VERSION}
                        for r in args.repairs:
                            upto = turns[:r]
                            row[f"nontrivial@{r}"] = any(x["nontrivial"] for x in upto)
                            row[f"best_cert_fresh_strat@{r}"] = max(x["cert_fresh_strat"] for x in upto)
                    except torch.cuda.OutOfMemoryError as exc:
                        torch.cuda.empty_cache()
                        row = {"suite": suite, "env": name, "n": n, "mode": mode,
                               "error": f"OutOfMemoryError: {str(exc)[:200]}",
                               "turns_before_oom": len(turns),
                               "state_version": task["state_version"], "gate_version": GATE_VERSION}
                    torch.cuda.empty_cache()
                    fh.write(json.dumps(row) + "\n")
                    fh.flush()
                    print(json.dumps({k: v for k, v in row.items() if k not in ("turns", "trivial")}), flush=True)
                    rows.append(row)
    summary = {}
    for n in args.ns:
        for mode in args.modes:
            sel = [r for r in rows if r["n"] == n and r["mode"] == mode and "error" not in r]
            if not sel:
                continue
            summary[f"N{n}_{mode}"] = {
                f"nontrivial@{r}": sum(x[f"nontrivial@{r}"] for x in sel) for r in args.repairs
            } | {"n_envs": len(sel)}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v2", action="store_true",
                   help="v2 grid on rl_val + maze/pendulum; --out is a directory")
    p.add_argument("--no-spec", action="store_true",
                   help="v2: omit the SPEC line. Default keeps the current prompt")
    p.add_argument("--param-fit", action="store_true",
                   help="v2: ask for PARAMS placeholders and fit them on T_fit before the gate")
    p.add_argument("--ns", nargs="+", type=int, default=[4, 8, 16, 32, 64])
    p.add_argument("--modes", nargs="+", default=["full", "diff"])
    p.add_argument("--operating-point", action="store_true",
                   help="keep MiniGrid chain and 16-game full; skip the other pairs")
    p.add_argument("--repairs", nargs="+", type=int, default=[1, 3], help="1 = single turn; 3 = up to 3 repair turns")
    p.add_argument("--lengths-only", action="store_true")
    p.add_argument("--base-model", default="Qwen/Qwen3.5-4B")
    p.add_argument("--adapter", default=None)
    p.add_argument("--limit", type=int, default=0, help="cap envs per suite (0 = all)")
    p.add_argument("--offset", type=int, default=0, help="skip this many envs per suite")
    p.add_argument("--suites", nargs="+", default=["game", "minigrid"])
    p.add_argument("--envs", nargs="*", default=None, help="explicit env names; overrides suite listing")
    p.add_argument("--minigrid-split", default="rl",
                   help="v2 with --envs suite:name: seed range for MiniGrid tasks (coldstart = training envs)")
    p.add_argument("--game-split", default="rl",
                   help="seed range for 16-game tasks. coldstart is unused by training and is the validation range")
    p.add_argument("--seed", type=int, default=0,
                   help="index inside the fit and fresh seed halves")
    p.add_argument("--sample-k", type=int, default=1,
                   help="v2: sample k programs per turn and keep the best on T_fit (1 = greedy)")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--n-train", type=int, default=32)
    p.add_argument("--n-held", type=int, default=30)
    p.add_argument("--max-new", type=int, default=700)
    p.add_argument("--done", type=Path, default=None,
                   help="jsonl of finished v2 cells to skip; OOM cells are retried")
    p.add_argument("--tokenizer", default="Qwen/Qwen3.5-4B")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.v2:
        return run_v2(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    tok_count = None
    try:
        from transformers import AutoTokenizer
        tok_count = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    except Exception as exc:  # noqa: BLE001
        print(f"tokenizer fallback chars/4 ({exc})", flush=True)

    student = None
    if not args.lengths_only:
        student = load_student(args.base_model, args.adapter)

    tasks = []
    if args.envs:
        known = set(all_envs())
        for name in args.envs:
            kind = "game" if name in known else "minigrid"
            tasks.append((kind, name))
    else:
        if "game" in args.suites:
            tasks += [("game", n) for n in game_tasks(args.limit, args.offset)]
        if "minigrid" in args.suites:
            tasks += [("minigrid", n) for n in minigrid_tasks(args.limit, args.offset)]
    rows = []
    with args.out.open("w", encoding="utf-8") as fh:
        for kind, name in tasks:
            env, train, held = transitions_for(kind, name, max(args.ns), args.n_held, seed=0)
            for n in args.ns:
                for mode in args.modes:
                    for repairs in args.repairs:
                        shown = train[: max(args.ns)]
                        msgs = build_prompt(env, shown, spec=True, mode=mode, n=n, strategy="stratified",
                                            rng=np.random.default_rng(n), include_reward=True)
                        plen = token_len(msgs[0]["content"] + "\n" + msgs[1]["content"], tok_count)
                        row = {"suite": kind, "env": name, "n": n, "mode": mode, "repairs": repairs,
                               "prompt_tokens": plen}
                        if student is not None:
                            code, error = "", ""
                            last = None
                            for turn in range(repairs):
                                msgs = build_prompt(
                                    env, shown, spec=True, mode=mode, n=n, strategy="stratified",
                                    rng=np.random.default_rng(n), include_reward=True,
                                    code=code or None, counterexamples=error or None,
                                )
                                code, n_new = generate(student[0], student[1], msgs, args.max_new)
                                kind_gate = "disc" if env.get("actions") else "cont"
                                last = grade(code, held, kind=kind_gate)
                                if gate_certified(last, kind_gate):
                                    break
                                error = "\n".join(last.get("counterexamples") or [])
                            kind_gate = "disc" if env.get("actions") else "cont"
                            row["next_match"] = last["next_match"] if last else 0.0
                            row["all_match"] = last["all_match"] if last else 0.0
                            row["raw_head"] = code[:500]
                            row["n_new_tokens"] = n_new
                            row["certified"] = bool(last and gate_certified(last, kind_gate))
                            row["gate_version"] = GATE_VERSION
                            row["state_version"] = env.get("state_version", "v1")
                            row["turns"] = turn + 1
                        fh.write(json.dumps(row) + "\n")
                        fh.flush()
                        print(json.dumps(row), flush=True)
                        rows.append(row)
    summary = {"n_rows": len(rows), "lengths_only": args.lengths_only,
               "max_prompt_tokens": max((r["prompt_tokens"] for r in rows), default=0),
               "out": str(args.out)}
    summary_path = args.out.with_name(args.out.stem + "_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
