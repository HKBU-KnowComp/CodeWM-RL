"""Summarize the controlled reward ablation (GRPO from SFT-v3, reward mode x seed).

Per run: dev14 offline accuracy of the T_fit-selected program, per-action next-state
accuracy on held-out MiniGrid transitions (navigation, effective pickup/drop/toggle, no-op
pickup), training-time no-op collapse diagnostics, and dev14 closed-loop success if a control
result is given.

Usage:
  python3.11 scripts/paper/reward_ablation_report.py [--control runs/v2/control/reward_ablation]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "paper"))

import offline_metrics as om  # noqa: E402
import per_action_accuracy as pa  # noqa: E402

RUNS = {
    "sft3": (None, "pysft3_dev14"),
    "macro_s0": ("v3", "pygrpo3_dev14"),
    "uniform_s0": ("abl_uniform_s0", "abl_uniform_s0_dev14"),
    "effect_s0": ("abl_effect_s0", "abl_effect_s0_dev14"),
    "macro_s1": ("abl_macro_s1", "abl_macro_s1_dev14"),
    "uniform_s1": ("abl_uniform_s1", "abl_uniform_s1_dev14"),
    "effect_s1": ("abl_effect_s1", "abl_effect_s1_dev14"),
}


def per_action(probe: str) -> dict:
    hits: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    prog_pickup = []
    for f in sorted((om.PROBE / probe / "envs").glob("minigrid__*.json")):
        rec = json.loads(f.read_text())
        rows = pa.hard_rows(rec["spec"])
        ok = pa.row_correct(pa.selected_state_code(rec), rows)
        ph = [0, 0]
        for t, c in zip(rows, ok):
            g = pa.group_of(t)
            hits[g][0] += int(c)
            hits[g][1] += 1
            if g == "pickup":
                ph[0] += int(c)
                ph[1] += 1
        if ph[1]:
            prog_pickup.append(ph[0] / ph[1])
    out = {g: round(k / n, 4) for g, (k, n) in sorted(hits.items()) if n}
    out["programs_pickup_ge_0.5"] = f"{sum(p >= 0.5 for p in prog_pickup)}/{len(prog_pickup)}"
    return out


def train_diag(run: str) -> dict:
    log = ROOT / "runs" / "v2" / "py_grpo" / run / "train_log.jsonl"
    if not log.exists():
        return {}
    rows = [json.loads(x) for x in log.read_text().splitlines() if x.strip()]
    diag = [r for r in rows if "interact_eff" in r]
    if not diag:
        return {"n_logged": 0}
    third = max(1, len(diag) // 3)
    first, last = diag[:third], diag[-third:]

    def mean(xs, k):
        return round(sum(x[k] for x in xs) / len(xs), 4)

    return {
        "n_logged": len(diag),
        "interact_eff_first": mean(first, "interact_eff"),
        "interact_eff_last": mean(last, "interact_eff"),
        "shortcut_first": mean(first, "shortcut_rate"),
        "shortcut_last": mean(last, "shortcut_rate"),
        "curve": [
            {"step": r["step"], "turn": r["turn"], "interact_eff": r["interact_eff"], "shortcut": r["shortcut_rate"]}
            for r in diag
        ],
    }


def control(path: Path | None) -> dict:
    if path is None or not (path / "results.json").exists():
        return {}
    res = json.loads((path / "results.json").read_text())
    by: dict[str, list[float]] = defaultdict(list)
    for env in res["envs"].values():
        for lbl, pol in env["policies"].items():
            by[lbl].append(pol["summary"]["success_rate"])
    return {lbl: round(100 * sum(v) / len(v), 1) for lbl, v in by.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--control", type=Path, default=ROOT / "runs" / "v2" / "control" / "reward_ablation")
    ap.add_argument("--out", type=Path, default=ROOT / "scripts" / "paper" / "reward_ablation.json")
    args = ap.parse_args()
    ctrl = control(args.control)
    out = {}
    for name, (train_run, probe) in RUNS.items():
        if not (om.PROBE / probe / "envs").exists():
            print(name, "missing probe", probe)
            continue
        off = om.summarize(probe, "dev14")
        rec = {
            "dev14_all": off["all"]["sel_hard_all"],
            "dev14_grid": off["minigrid"]["sel_hard_all"],
            "pass": off["all"]["pass"],
            "compile": off["compile_rate"],
            "copy": off["copy_rate"],
            "per_action": per_action(probe),
            "train": train_diag(train_run) if train_run else {},
            "success": ctrl.get(name),
        }
        out[name] = rec
        brief = {k: v for k, v in rec.items() if k != "train"}
        brief["train"] = {k: v for k, v in rec["train"].items() if k != "curve"}
        print(name, json.dumps(brief))
    args.out.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
