"""Reward earned by shortcut StateModels on real MiniGrid fitting data, per reward mode.

For every MiniGrid/BabyAI environment used as a real GRPO training prompt (hard24 pool) and
every dev14 grid environment, we take the 8-episode fitting buffer and score three idealized
programs without writing code for them:

  exact     correct on every transition;
  noop      correct on navigation, treats pickup/drop/toggle as no-ops (only clocks advance);
  pickup    like noop but also correct on effective pickups (drop/toggle still no-ops).

Modes `uniform`, `macro`, and `effect` are the formulas of
`codewm_rl.py_rl_reward.score_state_candidate`; `effect_mixed` and `macro_only` are
untrained variants for comparison.

Usage: python3.11 scripts/paper/reward_landscape.py [--out scripts/paper/reward_landscape.json]
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import io
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from codewm_rl.factored_py import clock_fields, transition_changes_state  # noqa: E402
from codewm_rl.probe_envs import DEV14_ENVS, load_coldstart_minigrid_envs, probe_buffers  # noqa: E402

INTERACT = {3, 4, 5}
SEED_OFFSETS = (0, 16, 32)
MODES = ("uniform", "macro", "macro_only", "effect_field", "effect")


def noop_pred(t: dict, clocks: frozenset[str]) -> dict:
    p = copy.deepcopy(t["s"])
    for k in clocks:
        p[k] = p[k] + 1
    return p


def score(preds: list[dict], rows: list[dict], clocks: frozenset[str], mode: str) -> float:
    n = len(rows)
    ok = [p == t["next"] for p, t in zip(preds, rows)]
    keys = sorted(rows[0]["next"])
    field = sum(sum(p.get(k) == t["next"].get(k) for p, t in zip(preds, rows)) / n for k in keys) / len(keys)
    nxt = sum(ok) / n
    act: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    grp: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for c, t in zip(ok, rows):
        a = str(t["a"])
        g = f"{a}|{'eff' if transition_changes_state(t, clocks) else 'noop'}"
        act[a][0] += c
        act[a][1] += 1
        grp[g][0] += c
        grp[g][1] += 1
    macro = sum(h / m for h, m in act.values()) / len(act)
    eff = sum(h / m for h, m in grp.values()) / len(grp)
    exact = 0.2 if nxt >= 1.0 else 0.0
    if mode == "uniform":
        return 0.1 + 0.3 * field + 0.4 * nxt + exact
    if mode == "effect":
        return 0.1 + 0.7 * eff + exact
    if mode == "macro_only":
        return 0.1 + 0.7 * macro + exact
    if mode == "effect_field":
        return 0.1 + 0.2 * field + 0.5 * eff + exact
    return 0.1 + 0.2 * field + 0.2 * nxt + 0.3 * macro + exact


def analyse(spec: str, off: int) -> dict | None:
    with contextlib.redirect_stdout(io.StringIO()):
        _env, kind, rows, *_ = probe_buffers(spec, episodes=8, steps=80, seed_offset=off)
    if kind != "disc" or not rows:
        return None
    clocks = clock_fields(rows)
    eff_rows = [t for t in rows if int(t["a"]) in INTERACT and transition_changes_state(t, clocks)]
    if not eff_rows:
        return None
    noop = [t["next"] if int(t["a"]) not in INTERACT else noop_pred(t, clocks) for t in rows]
    pick = [t["next"] if int(t["a"]) not in (4, 5) else noop_pred(t, clocks) for t in rows]
    exact = [t["next"] for t in rows]
    out = {
        "n": len(rows),
        "frac_interact": round(sum(int(t["a"]) in INTERACT for t in rows) / len(rows), 4),
        "frac_effective": round(len(eff_rows) / len(rows), 4),
    }
    for mode in MODES:
        r_exact = score(exact, rows, clocks, mode)
        r_noop = score(noop, rows, clocks, mode)
        r_pick = score(pick, rows, clocks, mode)
        out[mode] = {
            "exact": round(r_exact, 4),
            "noop": round(r_noop, 4),
            "pickup_only": round(r_pick, 4),
            "dense_gap_noop": round(r_exact - 0.2 - r_noop, 4),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "scripts" / "paper" / "reward_landscape.json")
    args = ap.parse_args()
    train = load_coldstart_minigrid_envs(deterministic_only=True, hard_only=True)
    dev = [e for e in DEV14_ENVS if e.startswith("minigrid:")]
    res: dict[str, dict] = {}
    for spec in train + dev:
        offs = SEED_OFFSETS if spec in train else (0,)
        for off in offs:
            r = analyse(spec, off)
            if r is not None:
                res[f"{spec}@s{off}"] = {"split": "train" if spec in train else "dev14", **r}
                print(spec, off, json.dumps({m: r[m]["noop"] for m in MODES}), flush=True)
    summ = {}
    for split in ("train", "dev14"):
        rows = [v for v in res.values() if v["split"] == split]
        if not rows:
            continue
        s = {"n_buffers": len(rows), "frac_effective": round(sum(r["frac_effective"] for r in rows) / len(rows), 4)}
        for mode in MODES:
            for key in ("noop", "pickup_only", "dense_gap_noop"):
                s[f"{mode}_{key}"] = round(sum(r[mode][key] for r in rows) / len(rows), 4)
        summ[split] = s
    print(json.dumps(summ, indent=2))
    args.out.write_text(json.dumps({"summary": summ, "buffers": res}, indent=2) + "\n")


if __name__ == "__main__":
    main()
