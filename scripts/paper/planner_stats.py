"""Closed-loop statistics for SFT and CodeWM-RL under the default and the revised planner.

Both planners are evaluated with the precision-preserving and planner-optimism selector
(effect_prec_opt) on validation (14), the original test set (14 discrete) and the six added
BabyAI tasks (C6). Paired differences use the two-stage bootstrap of make_figures.py.

Outputs scripts/paper/planner_stats.json.

Usage: python3.11 scripts/paper/planner_stats.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "paper"))

from eval_wm_control import _episode_success  # noqa: E402
from make_figures import boot_indices, boot_mean, group  # noqa: E402

CTRL = ROOT / "runs" / "v2" / "control"

# (split, control dir, {key: policy name in that dir})
SOURCES = {
    "default": [
        ("val", "decoupled_effect_dev14_effect_prec_opt",
         {"sft": "sft3", "codewm_s0": "decoupled_effect_s0", "codewm_s1": "decoupled_effect_s1", "codewm_s2": "decoupled_effect_s2"}),
        ("t14", "decoupled_effect_test16_effect_prec_opt",
         {"sft": "sft3", "codewm_s0": "decoupled_effect_s0", "codewm_s1": "decoupled_effect_s1", "codewm_s2": "decoupled_effect_s2"}),
        ("c6", "decoupled_effect_confirm6_effect_prec_opt",
         {"sft": "sft3", "codewm_s0": "decoupled_effect_s0", "codewm_s1": "decoupled_effect_s1", "codewm_s2": "decoupled_effect_s2"}),
    ],
    "revised": [
        ("val", "v3_dev14_effect_prec_opt",
         {"sft": "sft3", "codewm_s0": "codewm_s0", "codewm_s1": "codewm_s1", "codewm_s2": "codewm_s2"}),
        ("t14", "rev_test16_effect_prec_opt",
         {"sft": "sft3", "codewm_s0": "codewm_s0", "codewm_s1": "codewm_s1", "codewm_s2": "codewm_s2"}),
        ("c6", "rev_confirm6_effect_prec_opt",
         {"sft": "sft3", "codewm_s0": "codewm_s0", "codewm_s1": "codewm_s1", "codewm_s2": "codewm_s2"}),
    ],
}
SUBSETS = {"val": ["val"], "t20": ["t14", "c6"], "all34": ["val", "t14", "c6"]}
B_SEED = 0


def _load_dir(cdir: str) -> dict[str, dict]:
    path = CTRL / cdir
    files = [path / "results.json"] if (path / "results.json").exists() else sorted(path.glob("*/results.json"))
    envs: dict[str, dict] = {}
    for f in files:
        envs.update(json.loads(f.read_text())["envs"])
    return envs


def _matrix(envs: dict[str, dict], policy: str) -> tuple[list[str], np.ndarray]:
    specs = sorted(envs)
    rows = []
    for s in specs:
        e = envs[s]
        eps = e["policies"].get(policy, {}).get("episodes")
        rows.append([float(_episode_success(s, ep, int(e["max_steps"]))) for ep in eps] if eps else [0.0] * 10)
    return specs, np.array(rows, dtype=float)


def main() -> None:
    out: dict = {}
    for planner, parts in SOURCES.items():
        mats: dict[str, dict[str, np.ndarray]] = {}
        specs: dict[str, list[str]] = {}
        for split, cdir, keys in parts:
            envs = _load_dir(cdir)
            mats[split] = {}
            for key, pol in keys.items():
                specs[split], mats[split][key] = _matrix(envs, pol)
            mats[split]["codewm"] = sum(mats[split][f"codewm_s{i}"] for i in range(3)) / 3
        res: dict = {}
        for name, splits in SUBSETS.items():
            m = {k: np.concatenate([mats[s][k] for s in splits]) for k in mats[splits[0]]}
            sp = [x for s in splits for x in specs[s]]
            entry = {"n_env": len(sp)}
            for k, v in m.items():
                entry[k] = round(100 * float(v.mean()), 1)
            if name == "t20":
                for g in ("minigrid", "arcade"):
                    idx = [i for i, s in enumerate(sp) if group(s) == g]
                    entry[f"{g}_n"] = len(idx)
                    for k in ("sft", "codewm"):
                        entry[f"{g}_{k}"] = round(100 * float(m[k][idx].mean()), 1)
                for k in ("sft", "codewm_s0", "codewm_s1", "codewm_s2"):
                    entry[f"{k}_sd_eval_seeds"] = round(100 * float(m[k].mean(axis=0).std(ddof=1)), 1)
                pooled = np.concatenate([m[f"codewm_s{i}"] for i in range(3)], axis=1)
                entry["codewm_sd_pooled"] = round(100 * float(pooled.mean(axis=0).std(ddof=1)), 1)
            rng = np.random.default_rng(B_SEED)
            ei, si = boot_indices(len(sp), 10, rng)
            diff = boot_mean(m["codewm"], ei, si) - boot_mean(m["sft"], ei, si)
            lo, hi = np.percentile(diff, [2.5, 97.5])
            entry["codewm-sft"] = {"mean": round(100 * float(m["codewm"].mean() - m["sft"].mean()), 1),
                                   "ci": [round(100 * float(lo), 1), round(100 * float(hi), 1)]}
            res[name] = entry
        out[planner] = res
    path = ROOT / "scripts" / "paper" / "planner_stats.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
