"""Print every test-set number used in the paper (Tables 2, 3, 5 and the text).

The test set is the union of the original 16 environments and the BabyAI environments added
after all rewards and checkpoints were frozen, minus paper_exclusions.EXCLUDED_ENVS (21 offline,
19 closed-loop). Run offline_metrics.py, per_action_accuracy.py and make_figures.py first.

Usage: python3.11 scripts/paper/test_set_summary.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts" / "paper"

OFF = json.loads((SCRIPTS / "offline_metrics.json").read_text())["test"]
CTRL = json.loads((SCRIPTS / "control_stats.json").read_text())["test"]
PA16 = json.loads((SCRIPTS / "per_action_accuracy_test16.json").read_text())
PA6 = json.loads((SCRIPTS / "per_action_accuracy_confirm6.json").read_text())

SEEDS = {
    "uniform": ["abl_uniform_s0", "abl_uniform_s1", "abl_uniform_s2"],
    "macro": ["pygrpo3", "abl_macro_s1", "abl_macro_s2"],
    "effect": ["abl_effect_s0", "abl_effect_s1", "abl_effect_s2"],
    "macro_gifmcts": ["pygrpo3_gifmcts", "abl_macro_s1_gifmcts", "abl_macro_s2_gifmcts"],
    "effect_gifmcts": ["abl_effect_s0_gifmcts", "abl_effect_s1_gifmcts", "abl_effect_s2_gifmcts"],
}
CTRL_KEY = {
    "base4b": "base4b", "base4b_worldcoder": "base4b_worldcoder", "base4b_gifmcts": "base4b_gifmcts",
    "pysft3": "sft3", "pysft3_gifmcts": "sft3_gifmcts", "pygrpo3_gifmcts": "grpo3_gifmcts",
    "abl_effect_s0_gifmcts": "effect_s0_gifmcts", "teacher": "teacher",
    "abl_macro_only_s0": "macro_only_s0", "abl_effect_field_s0": "effect_field_s0",
    "uniform": "uniform_mean", "macro": "macro_mean", "effect": "effect_mean",
    "macro_gifmcts": "macro_gifmcts_mean", "effect_gifmcts": "effect_gifmcts_mean",
}


def pooled(run: str, group: str) -> tuple[float, int, int, int]:
    a, b = PA16[f"{run}_test16"], PA6[f"{run}_confirm6"]
    n = a[group]["n"] + b[group]["n"]
    acc = (a[group]["acc"] * a[group]["n"] + b[group]["acc"] * b[group]["n"]) / n
    pa = [int(x) for x in a["programs_effective_pickup_ge_0.5"].split("/")]
    pb = [int(x) for x in b["programs_effective_pickup_ge_0.5"].split("/")]
    return acc, n, pa[0] + pb[0], pa[1] + pb[1]


def off_row(names: list[str]) -> str:
    vals = {g: np.mean([OFF[n][g]["sel_hard_all"] for n in names]) for g in ("all", "minigrid", "arcade", "other")}
    passes = "/".join(str(OFF[n]["all"]["pass"]) for n in names)
    comp = [OFF[n]["compile_rate"] for n in names]
    copy = [OFF[n]["copy_rate"] for n in names]
    return (f"all {vals['all']:.3f} grid {vals['minigrid']:.3f} arc {vals['arcade']:.3f} ode {vals['other']:.3f} "
            f"pass {passes} | compile {min(comp):.3f}-{max(comp):.3f} copy {min(copy):.3f}-{max(copy):.3f}")


def ctrl_row(key: str) -> str:
    parts = []
    for g in ("all", "minigrid", "arcade"):
        s = CTRL[g].get(key)
        if s:
            parts.append(f"{g}({CTRL[g]['n_env']}) {100 * s['mean']:.1f} [{100 * s['ci'][0]:.1f}, {100 * s['ci'][1]:.1f}]")
    return "  ".join(parts)


def main() -> None:
    print("== Offline accuracy and closed-loop success (Table 2) ==")
    for name in ["base4b", "base4b_worldcoder", "base4b_gifmcts", "pysft3", "pysft3_gifmcts",
                 "uniform", "macro", "pygrpo3_gifmcts", "effect", "abl_effect_s0_gifmcts", "teacher",
                 "abl_macro_only_s0", "abl_effect_field_s0", "macro_gifmcts", "effect_gifmcts"]:
        names = SEEDS.get(name, [name])
        if not all(n in OFF for n in names):
            print(f"{name:24s} offline: missing")
        else:
            print(f"{name:24s} {off_row(names)}")
        print(f"{'':24s} ctrl: {ctrl_row(CTRL_KEY[name])}")
    print("random ctrl:", ctrl_row("random"))

    print("\n== Paired differences in closed-loop success ==")
    for g in ("all", "minigrid", "arcade"):
        for k, v in CTRL[g].items():
            if "-" in k and isinstance(v, dict):
                print(f"{g:8s} {k:36s} {100 * v['mean']:+.1f} [{100 * v['ci'][0]:.1f}, {100 * v['ci'][1]:.1f}]")

    print("\n== Per-action accuracy on grid environments, pooled over transitions (Table 3, Fig. 3b) ==")
    runs = {"sft": ["pysft3"], **SEEDS, "macro_only": ["abl_macro_only_s0"], "effect_field": ["abl_effect_field_s0"]}
    for name, rs in runs.items():
        if not all(f"{r}_test16" in PA16 and f"{r}_confirm6" in PA6 for r in rs):
            continue
        row = []
        for g in ("pickup", "toggle", "drop", "nav"):
            accs = [pooled(r, g)[0] for r in rs]
            row.append(f"{g} {100 * np.mean(accs):.1f}" + (f" ({', '.join(f'{100 * a:.1f}' for a in accs)})" if len(rs) > 1 else ""))
        progs = [pooled(r, "pickup")[2:] for r in rs]
        k, n = sum(p[0] for p in progs), sum(p[1] for p in progs)
        print(f"{name:13s} " + "; ".join(row) + f"; programs with pickup>=0.5: {k}/{n}")
    print("transition counts:", {g: pooled("pysft3", g)[1] for g in ("nav", "pickup", "drop", "toggle")})

    print("\n== Per-seed closed-loop success (all test environments) ==")
    for fam in ("uniform", "macro", "effect"):
        print(fam, [round(100 * CTRL["all"][f"{fam}_s{i}"]["mean"], 1) for i in range(3)])


if __name__ == "__main__":
    main()
