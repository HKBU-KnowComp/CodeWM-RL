"""Closed-loop success for every row of the paper's adapter and selection table (tab:decoupled_full)
and the decoupled control column of the reward table (tab:ablation).

Columns: Val (dev14), T14 (test16 discrete), C (confirm6 minus paper_exclusions.EXCLUDED_ENVS),
T (T14 and C pooled over environments) and All (dev14, T14 and C pooled).  Multi-run rows average
the per-run values (an arm may be named differently per suite); an arm missing from an environment scores 0.

Usage: python3.11 scripts/paper/decoupled_full_table.py
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from eval_wm_control import _episode_success  # noqa: E402
from paper_exclusions import is_excluded  # noqa: E402

CTRL = ROOT / "runs" / "v2" / "control"


def runs(arm: str, val: str, t14: str, c6: str) -> list[tuple[str, str, str, str]]:
    return [(arm.format(s), val, t14, c6) for s in range(3)]


def fam(arm: str, prefix: str, suffix: str) -> list[tuple[str, str, str, str]]:
    return runs(arm, f"{prefix}_dev14_{suffix}", f"{prefix}_test16_{suffix}", f"{prefix}_confirm6_{suffix}")


ROWS = [
    ("SFT (effect sel.)", [("sft3", "decoupled_effect_dev14_effect", "decoupled_effect_test16_effect",
                            "decoupled_effect_confirm6_effect")]),
    ("SFT + prec. & opt.", [("sft3", "decoupled_effect_dev14_effect_prec_opt",
                             "decoupled_effect_test16_effect_prec_opt",
                             "decoupled_effect_confirm6_effect_prec_opt")]),
    ("Shared effect GRPO", [((f"abl_effect_s{s}", f"effect_s{s}", f"effect_s{s}"), "abl_effect_dev14_effect",
                             "effsel_bal_test16", "effsel_bal_confirm6") for s in range(3)]),
    ("Shared + length tie-break", fam("abl_effect_s{}", "abl_effect", "effect_mdl")),
    ("Shared + prec. & opt.", fam("abl_effect_s{}", "abl_effect", "effect_prec_opt")),
    ("Shared strat. outcome, 24 MiniGrid", fam("dual_effect_s{}", "dual_effect", "mean")),
    ("Shared strat. outcome, 34 MiniGrid", fam("dual_effect_all34_s{}", "dual_effect_all34", "mean")),
    ("Shared outcome RL proc. only", fam("procB_effect_s{}", "procB_effect", "effect")),
    ("Shared no outcome RL", fam("phaseA_only_s{}", "phaseA_only", "effect")),
    ("Decoupled uniform GRPO", fam("decoupled_uniform_s{}", "decoupled_uniform", "effect")),
    ("Decoupled effect GRPO", fam("decoupled_effect_s{}", "decoupled_effect", "effect")),
    ("Decoupled + length tie-break", fam("decoupled_effect_s{}", "decoupled_effect", "effect_mdl")),
    ("Decoupled + optimism filtering", fam("decoupled_effect_s{}", "decoupled_effect", "effect_opt")),
    ("Decoupled + prec. & opt.", fam("decoupled_effect_s{}", "decoupled_effect", "effect_prec_opt")),
    ("Revised SFT", [("sft3", "rev_revbase_dev14_effect_prec_opt", "rev_revbase_test16_effect_prec_opt",
                      "rev_revbase_confirm6_effect_prec_opt")]),
    ("Revised CodeWM-RL", fam("codewm_s{}", "rev_dabl_ue", "effect_prec_opt")),
    # decoupled reward-ablation arms of the main-text reward table (SFT outcome adapter)
    ("Revised decoupled uniform", fam("unif_s{}", "rev_dabl_ue", "effect_prec_opt")),
    ("Revised decoupled action-balanced", fam("act_s{}", "rev_dabl_act", "effect_prec_opt")),
]

_cache: dict[str, dict] = {}


def load(d: str) -> dict:
    if d not in _cache:
        files = sorted(glob.glob(str(CTRL / d / "*" / "results.json"))) or [str(CTRL / d / "results.json")]
        out = {}
        for f in files:
            envs = json.load(open(f))["envs"]
            items = envs.items() if isinstance(envs, dict) else [(x["env"], x) for x in envs]
            for name, x in items:
                if is_excluded(name):
                    continue
                out[name] = {p: [float(_episode_success(name, ep, int(x["max_steps"]))) for ep in v["episodes"]]
                             for p, v in x["policies"].items()}
        _cache[d] = out
    return _cache[d]


def rates(d: str, arm: str) -> list[float]:
    m = load(d)
    if not any(arm in e for e in m.values()):
        raise KeyError(f"{arm} not in {d}")
    return [100 * sum(m[e].get(arm, [0] * 10)) / 10 for e in sorted(m)]


def mean(x: list[float]) -> float:
    return sum(x) / len(x)


def main() -> None:
    print(f'{"row":36s} {"Val":>5s} {"T14":>5s} {"C":>5s} {"T":>5s} {"All":>5s}   n(val/t14/c)')
    for name, rs in ROWS:
        cols = [[] for _ in range(5)]
        for arm, dv, dt, dc in rs:
            av, at, ac = arm if isinstance(arm, tuple) else (arm,) * 3
            v, t, c = rates(dv, av), rates(dt, at), rates(dc, ac)
            for col, x in zip(cols, (v, t, c, t + c, v + t + c)):
                col.append(mean(x))
        print(f"{name:36s} " + " ".join(f"{mean(c):5.1f}" for c in cols) + f"   {len(v)}/{len(t)}/{len(c)}")


if __name__ == "__main__":
    main()
