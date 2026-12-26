"""Every fresh10 closed-loop number in the paper (Table 4, the extended table, and appendix text).

The suite is fresh10 minus paper_exclusions.EXCLUDED_ENVS (nine environments).  Success is
recomputed per episode with the rule of scripts/eval_wm_control.py; multi-run arms average the
per-run means.  The 4B revised-planner SFT/CodeWM-RL control directory was later overwritten by the
9B SFT run, so that arm is read from the per-environment success lines of its slurm logs.

Usage: python3.11 scripts/paper/fresh_table.py [--no-exclude]
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from eval_wm_control import _episode_success  # noqa: E402
from paper_exclusions import is_excluded  # noqa: E402

CTRL = ROOT / "runs" / "v2" / "control"
SLURM = ROOT / "runs" / "slurm"
REV_4B_LOGS = [f"dc-rev-fresh10-{j}.out" for j in range(38236, 38246)]

ROWS = [
    ("Claude Opus 5.5, zero-shot", "rev_zsfresh10_effect_prec_opt", ["zs_opus55"]),
    ("Gemini 3.1 Pro, zero-shot", "rev_zsfresh10_effect_prec_opt", ["zs_gem31pro"]),
    ("gpt-oss-120b, zero-shot", "rev_zsfresh10_effect_prec_opt", ["zs_gptoss120b"]),
    ("4B SFT", "rev_distil_fresh10_effect_prec_opt", ["sft3"]),
    ("4B CodeWM-RL", "LOG", ["codewm_s0", "codewm_s1", "codewm_s2"]),
    ("9B SFT", "rev_fresh10_effect_prec_opt", ["sft3_9b"]),
    ("9B CodeWM-RL", "rev_q9b_fresh10_effect_prec_opt", ["q9b_s0", "q9b_s1", "q9b_s2"]),
    ("Phi-4-mini SFT", "rev_phi4sft_fresh10_effect_prec_opt", ["phi4sft"]),
    ("Phi-4-mini CodeWM-RL (KL 0.1, lr 5e-6)", "rev_phi4lr5_fresh10_effect_prec_opt", ["phi4lr5_s0"]),
    ("Phi-4-mini CodeWM-RL (4B settings)", "rev_phi4cw_fresh10_effect_prec_opt", ["phi4codewm_s0"]),
    ("9B native reasoning, untrained", "rev_pool9b_think_fresh10_effect_prec_opt", ["base9b_think"]),
    ("9B SFT + verified reasoning traces", "rev_tsft9b_fresh10_effect_prec_opt", ["tsft_t"]),
    ("  + effect GRPO (state)", "rev_trrl9b_fresh10_effect_prec_opt", ["trl_t_s0", "trl_t_s1", "trl_t_s2"]),
    ("9B CodeWM-RL + reasoning, 2x calls", "rev_pool9b_think_fresh10_effect_prec_opt", ["pool_s0", "pool_s1", "pool_s2"]),
    ("9B CodeWM-RL + reasoning, equal calls", "rev_pool9b_think_k2_fresh10_effect_prec_opt",
     ["pool_k2_s0", "pool_k2_s1", "pool_k2_s2"]),
    ("4B SFT + frontier distillation", "rev_distil_fresh10_effect_prec_opt", ["sft4"]),
    ("  + effect GRPO (state)", "rev_distrl_s{}_fresh10_effect_prec_opt", ["dcodewm_s0", "dcodewm_s1", "dcodewm_s2"]),
    ("4B state RL, held-out reward", "rev_oos_state_4b_s0_fresh10_effect_prec_opt", ["oos_state_s0"]),
    ("  after distillation", "rev_oos_dst_st120_fresh10_effect_prec_opt", ["oos_dst_st120"]),
    ("4B plannability term (default planner)", "fresh10_planw03_effect_prec_opt",
     [f"decoupled_plan_w03_p03_s{i}" for i in range(3)]),
    ("4B same stream, no term (default planner)", "fresh10_planw0_effect",
     [f"decoupled_plan_w0_p03_s{i}" for i in range(3)]),
]


def load_dir(cdir: str) -> dict[str, dict[str, float]]:
    files = sorted((CTRL / cdir).glob("*/results.json")) or [CTRL / cdir / "results.json"]
    out: dict[str, dict[str, float]] = {}
    for f in files:
        for spec, e in json.loads(f.read_text())["envs"].items():
            out[spec] = {
                p: sum(float(_episode_success(spec, ep, int(e["max_steps"]))) for ep in v["episodes"]) / len(v["episodes"])
                for p, v in e["policies"].items()
            }
    return out


def load_logs() -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for name in REV_4B_LOGS:
        text = (SLURM / name).read_text()
        spec = re.search(r"env=(\S+)", text).group(1)
        line = re.findall(r"Mean success rate across evaluated envs: (.*)\. Elapsed", text)[-1]
        out[spec] = {k: float(v) / 100 for k, v in re.findall(r"(\w+)=([\d.]+)%", line)}
    return out


def main() -> None:
    exclude = "--no-exclude" not in sys.argv
    cache: dict[str, dict[str, dict[str, float]]] = {}
    for label, cdir, pols in ROWS:
        runs = []
        for i, p in enumerate(pols):
            d = cdir.format(i)
            if d not in cache:
                cache[d] = load_logs() if d == "LOG" else load_dir(d)
            m = cache[d]
            envs = sorted(s for s in m if not (exclude and is_excluded(s)))
            runs.append(100 * sum(m[s].get(p, 0.0) for s in envs) / len(envs))
        per_run = "/".join(f"{r:.1f}" for r in runs) if len(runs) > 1 else ""
        print(f"{label:44s} n={len(envs)}  {sum(runs) / len(runs):5.1f}  {per_run}")


if __name__ == "__main__":
    main()
