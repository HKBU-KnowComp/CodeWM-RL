"""Pre-registered fresh10 closed-loop results (configs/heldout_fresh10.yaml).

Environments in paper_exclusions.EXCLUDED_ENVS are dropped (nine environments remain).

Each arm uses the selector fixed on dev14; 3-seed arms are averaged per episode before the
two-stage (env, then episode) paired bootstrap against SFT. Writes fresh10_stats.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_figures as mf

ZS = ("zs_opus55", "zs_gem31pro", "zs_gptoss120b")
SEED_ARMS = {
    "codewm_rl": ("fresh10_base_effect", "decoupled_effect_s{}"),
    "stream_control": ("fresh10_planw0_effect", "decoupled_plan_w0_p03_s{}"),
    "plannability": ("fresh10_planw03_effect_prec_opt", "decoupled_plan_w03_p03_s{}"),
}


def main() -> None:
    sources = [("sft", "", "fresh10_base_effect", "sft3")]
    for arm, (cdir, key) in SEED_ARMS.items():
        sources += [(f"{arm}_s{i}", "", cdir, key.format(i)) for i in range(3)]
    for sel in ("effect_prec_opt", "mean"):
        sources += [(f"{m}_{sel}", "", f"fresh10_zs_{sel}", m) for m in ZS]
    specs, mats = mf.load_sources(sources)
    for arm in SEED_ARMS:
        mats[arm] = sum(mats[f"{arm}_s{i}"] for i in range(3)) / 3

    ei, si = mf.boot_indices(len(specs), 10, np.random.default_rng(0))
    boots = {k: mf.boot_mean(v, ei, si) for k, v in mats.items()}
    arms = ["sft", *SEED_ARMS] + [f"{m}_{s}" for s in ("effect_prec_opt", "mean") for m in ZS]
    out: dict = {"envs": {s: {a: round(float(mats[a][i].mean()), 4) for a in arms} for i, s in enumerate(specs)}, "arms": {}}
    for a in arms:
        d = boots[a] - boots["sft"]
        lo, hi = np.percentile(d, [2.5, 97.5])
        row = {
            "mean": round(float(mats[a].mean()), 4),
            "diff_vs_sft": round(float(mats[a].mean() - mats["sft"].mean()), 4),
            "diff_ci": [round(float(lo), 4), round(float(hi), 4)],
            "p_gt_sft": round(float((d > 0).mean()), 4),
        }
        if f"{a}_s0" in mats:
            row["seeds"] = [round(float(mats[f"{a}_s{i}"].mean()), 4) for i in range(3)]
        out["arms"][a] = row
        print(a, row)
    Path(__file__).with_name("fresh10_stats.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
