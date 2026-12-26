"""Mechanistic analysis of GRPO advantage inversion under uniform, macro, and effect rewards.

For every MiniGrid/BabyAI environment in existing SFT probe logs (which record k=4 independent
samples and up to 4 turns per sample), we take the model's real compiling StateModel candidates,
replay them on the 8-episode fitting buffer T_fit, and score them with `uniform`, `macro`, and
`effect` rewards. We then measure:

  1. Pairwise inversion rate: among same-environment pairs (shortcut, interactive) where
     `shortcut` gets navigation >= 0.9 but 0% effective interactions and `interactive` gets
     > 0% effective interactions, how often R(shortcut) > R(interactive).
  2. GRPO group advantage: on Turn-1 groups (k=4) and full candidate pools containing both
     shortcuts and interactive candidates, the mean GRPO advantage A of shortcuts vs
     interactive candidates and the fraction of shortcuts receiving positive advantage (A > 0).
  3. Within-environment rank correlation (Spearman rho) between reward R and effective
     interaction accuracy.

Usage: python3.11 scripts/paper/grpo_advantage_analysis.py
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from codewm_rl.probe_envs import probe_buffers  # noqa: E402
from codewm_rl.py_rl_reward import STATE_REWARD_MODES, grpo_advantages, score_state_candidate  # noqa: E402
from paper_exclusions import is_excluded  # noqa: E402

INTERACT = ("3", "4", "5")
NAV = ("0", "1", "2")
PROBE_DIRS = [
    ("sft0_dev14", ROOT / "runs/v2/py_probe/pysft2_dev14"),
    ("sft3_dev14", ROOT / "runs/v2/py_probe/pysft3_dev14"),
    ("sft3_test16", ROOT / "runs/v2/py_probe/pysft3_test16"),
    ("sft3_test", [ROOT / "runs/v2/py_probe/pysft3_test16", ROOT / "runs/v2/py_probe/pysft3_confirm6"]),
]


def _spearman(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 3 or len(set(xs)) < 2 or len(set(ys)) < 2:
        return None

    def ranks(vals: list[float]) -> list[float]:
        order = sorted(range(n), key=lambda i: vals[i])
        out = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            r = 0.5 * (i + j)
            for k in range(i, j + 1):
                out[order[k]] = r
            i = j + 1
        return out

    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den > 1e-12 else None


def _eff_and_nav(per_group: dict[str, float]) -> tuple[float | None, float | None]:
    eff = [per_group[f"{a}|eff"] for a in INTERACT if f"{a}|eff" in per_group]
    nav = [v for k, v in per_group.items() if k.split("|")[0] in NAV]
    if not eff or not nav:
        return None, None
    return sum(eff) / len(eff), sum(nav) / len(nav)


def analyse_probe(name: str, probe_dir: Path | list[Path]) -> dict:
    by_env: dict[str, list[dict]] = defaultdict(list)
    dirs = probe_dir if isinstance(probe_dir, list) else [probe_dir]
    for fp in sorted(f for d in dirs for f in (d / "envs").glob("minigrid__*.json")):
        rec = json.loads(fp.read_text())
        if is_excluded(rec["spec"]):
            continue
        by_env[rec["spec"]].append(rec)

    fit_cache: dict[str, list[dict]] = {}
    env_cands: dict[str, list[dict]] = {}

    for spec, recs in sorted(by_env.items()):
        with contextlib.redirect_stdout(io.StringIO()):
            _env, kind, fit, *_ = probe_buffers(spec, episodes=8, steps=80)
        fit_cache[spec] = fit
        seen: set[str] = set()
        cands: list[dict] = []
        for rec in sorted(recs, key=lambda r: r.get("sample", 0)):
            for t in rec.get("state_turns") or []:
                code = (t.get("code") or "").strip()
                if not code or not t.get("compile_ok"):
                    continue
                is_t1 = int(t.get("turn", 0)) == 0
                key = f"{rec.get('sample')}:{t.get('turn')}:{hash(code)}"
                if key in seen:
                    continue
                seen.add(key)
                scores = {}
                per_group = None
                for mode in STATE_REWARD_MODES:
                    sc = score_state_candidate(code, fit, kind, None, reward_mode=mode)
                    scores[mode] = sc["reward"]
                    if per_group is None:
                        per_group = sc["per_group_match"]
                eff, nav = _eff_and_nav(per_group or {})
                if eff is None or nav is None:
                    continue
                cands.append({
                    "sample": rec.get("sample", 0),
                    "turn": t.get("turn", 0),
                    "is_t1": is_t1,
                    "eff": eff,
                    "nav": nav,
                    "shortcut": (nav >= 0.9 and eff == 0.0),
                    "interactive": (eff > 0.0),
                    "scores": scores,
                })
        if cands:
            env_cands[spec] = cands

    mode_stats = {}
    for mode in STATE_REWARD_MODES:
        n_pairs = 0
        n_inv = 0
        n_ties = 0
        sh_advs: list[float] = []
        in_advs: list[float] = []
        rhos: list[float] = []
        sh_pos = 0
        n_mixed_envs = 0
        for spec, cands in env_cands.items():
            # Deduplicate by (scores, eff, nav) for pairwise/pool checks
            shortcuts = [c for c in cands if c["shortcut"]]
            interactives = [c for c in cands if c["interactive"]]
            for s in shortcuts:
                for it in interactives:
                    n_pairs += 1
                    rs, ri = s["scores"][mode], it["scores"][mode]
                    if rs > ri + 1e-9:
                        n_inv += 1
                    elif abs(rs - ri) <= 1e-9:
                        n_ties += 1
            if shortcuts and interactives:
                n_mixed_envs += 1
                advs = grpo_advantages([c["scores"][mode] for c in cands])
                for c, a in zip(cands, advs):
                    if c["shortcut"]:
                        sh_advs.append(a)
                        sh_pos += int(a > 0)
                    elif c["interactive"]:
                        in_advs.append(a)
            rho = _spearman([c["scores"][mode] for c in cands], [c["eff"] for c in cands])
            if rho is not None:
                rhos.append(rho)
        mode_stats[mode] = {
            "n_envs": len(env_cands),
            "n_cands": sum(len(v) for v in env_cands.values()),
            "n_mixed_envs": n_mixed_envs,
            "n_shortcuts": len(sh_advs),
            "n_interactives": len(in_advs),
            "n_pairs": n_pairs,
            "inversion_rate": round(n_inv / n_pairs, 4) if n_pairs else None,
            "tie_rate": round(n_ties / n_pairs, 4) if n_pairs else None,
            "shortcut_mean_adv": round(sum(sh_advs) / len(sh_advs), 4) if sh_advs else None,
            "shortcut_pos_adv_rate": round(sh_pos / len(sh_advs), 4) if sh_advs else None,
            "interactive_mean_adv": round(sum(in_advs) / len(in_advs), 4) if in_advs else None,
            "mean_spearman_eff": round(sum(rhos) / len(rhos), 4) if rhos else None,
        }
    return mode_stats


def main() -> None:
    out = {}
    for name, pdir in PROBE_DIRS:
        if not all((d / "envs").exists() for d in (pdir if isinstance(pdir, list) else [pdir])):
            continue
        out[name] = analyse_probe(name, pdir)
        print(f"=== {name} ===")
        print(json.dumps(out[name], indent=2))
    out_path = ROOT / "scripts" / "paper" / "grpo_advantage_analysis.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print("wrote", out_path)


if __name__ == "__main__":
    main()
