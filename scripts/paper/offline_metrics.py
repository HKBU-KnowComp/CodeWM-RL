"""Aggregate offline world-model metrics from per-sample probe logs.

For each environment the probe stores k samples. We report
  * sel:    held-out accuracy of the sample with the highest T_fit joint accuracy
            (the sample a deployed system would choose; ties -> lowest sample index),
  * oracle: max held-out accuracy over the k samples (oracle selection, upper bound),
  * pass:   number of environments with at least one sample passing the hard gate,
  * compile / copy: fraction of generated turns that compile, and fraction of repair
            turns (turn >= 2) whose code is identical to the previous turn's code.

Usage: python3.11 scripts/paper/offline_metrics.py
"""

from __future__ import annotations

import json
from collections import defaultdict
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROBE = ROOT / "runs" / "v2" / "py_probe"
sys.path.insert(0, str(ROOT / "scripts"))

from paper_exclusions import is_excluded  # noqa: E402

TEST_PREFIXES = [
    "base4b", "base4b_worldcoder", "base4b_gifmcts", "pysft3", "pysft3_gifmcts",
    "abl_uniform_s0", "abl_uniform_s1", "abl_uniform_s2",
    "pygrpo3", "abl_macro_s1", "abl_macro_s2", "pygrpo3_gifmcts",
    "abl_macro_only_s0", "abl_effect_field_s0",
    "abl_effect_s0", "abl_effect_s1", "abl_effect_s2", "abl_effect_s0_gifmcts",
    "abl_effect_s1_gifmcts", "abl_effect_s2_gifmcts", "abl_macro_s1_gifmcts", "abl_macro_s2_gifmcts",
    "decoupled_effect_s0", "decoupled_effect_s1", "decoupled_effect_s2",
    "decoupled_effect_s0_gifmcts", "decoupled_effect_s1_gifmcts", "decoupled_effect_s2_gifmcts",
    "teacher",
]

# The test set is the union of the original 16 environments and the 6 BabyAI environments
# added after all rewards and checkpoints were frozen; a "+" joins the two probe directories.
# Environments in paper_exclusions.EXCLUDED_ENVS are dropped, leaving 21 test environments.
RUNS = {
    "dev14": ["pysft2_dev14", "pygrpo1_dev14", "GRPO1_FIT", "pygrpo2_hard_dev14", "pysft3_dev14", "pygrpo3_dev14", "TEACHER_DEV14"],
    "test": [f"{p}_test16+{p}_confirm6" for p in TEST_PREFIXES],
}


def group(spec: str) -> str:
    if spec.startswith("minigrid:"):
        return "minigrid"
    if spec.startswith(("game:", "lite:")) and spec.split(":")[1] not in {"pendulum", "spring"}:
        return "arcade"
    return "other"


def env_files(run: str, split: str) -> list[Path]:
    if run == "TEACHER_DEV14":
        # The teacher's dev14 logs are split across the original 6-env probe and the 8 added envs.
        files = sorted((PROBE / "teacher_dev14_new8" / "envs").glob("*.json"))
        specs = {json.loads(f.read_text())["spec"] for f in files}
        for f in sorted((PROBE / "teacher_factored_v2" / "envs").glob("*.json")):
            if json.loads(f.read_text())["spec"] not in specs:
                files.append(f)
        return files
    if run == "GRPO1_FIT":
        # grpo1 was evaluated before constant fitting existed; the two discrete-action ODEs were re-run with it.
        refit = sorted((PROBE / "pygrpo1_contfit_ode2" / "envs").glob("*.json"))
        names = {f.name.split("__s")[0] for f in refit}
        base = [f for f in sorted((PROBE / "pygrpo1_dev14" / "envs").glob("*.json")) if f.name.split("__s")[0] not in names]
        return base + refit
    if "+" in run:
        return [f for part in run.split("+") for f in env_files(part, split)]
    return sorted((PROBE / run / "envs").glob("*.json"))


def code_turns(rec: dict) -> list[list[dict]]:
    return [rec.get("state_turns") or [], rec.get("outcome_turns") or []]


def summarize(run: str, split: str) -> dict:
    by_env: dict[str, list[dict]] = defaultdict(list)
    n_turn = n_comp = n_rep = n_copy = 0
    for f in env_files(run, split):
        rec = json.loads(f.read_text())
        if is_excluded(rec["spec"]):
            continue
        by_env[rec["spec"]].append(rec)
        for turns in code_turns(rec):
            prev = None
            for t in turns:
                n_turn += 1
                n_comp += int(bool(t.get("compile_ok")))
                code = (t.get("code") or "").strip()
                if prev is not None:
                    n_rep += 1
                    n_copy += int(code == prev)
                prev = code
    envs = {}
    for spec, recs in sorted(by_env.items()):
        recs = sorted(recs, key=lambda r: r.get("sample", 0))
        fin = [r.get("final") or {} for r in recs]
        sel = max(range(len(fin)), key=lambda i: (fin[i].get("fit_all_match") or 0.0, -i))
        envs[spec] = {
            "k": len(recs),
            "group": group(spec),
            "sel_hard_all": fin[sel].get("hard_all_match") or 0.0,
            "sel_hard_next": fin[sel].get("hard_next_match") or 0.0,
            "oracle_hard_all": max((x.get("hard_all_match") or 0.0) for x in fin),
            "oracle_hard_next": max((x.get("hard_next_match") or 0.0) for x in fin),
            "pass": any(bool(x.get("hard_cert")) for x in fin),
        }
    out: dict = {"envs": envs}
    for g in ("all", "minigrid", "arcade", "other"):
        sub = [e for e in envs.values() if g == "all" or e["group"] == g]
        if not sub:
            continue
        out[g] = {
            "n": len(sub),
            "sel_hard_all": round(sum(e["sel_hard_all"] for e in sub) / len(sub), 3),
            "sel_hard_next": round(sum(e["sel_hard_next"] for e in sub) / len(sub), 3),
            "oracle_hard_all": round(sum(e["oracle_hard_all"] for e in sub) / len(sub), 3),
            "pass": sum(e["pass"] for e in sub),
        }
    out["compile_rate"] = round(n_comp / max(1, n_turn), 3)
    out["copy_rate"] = round(n_copy / max(1, n_rep), 3)
    return out


def main() -> None:
    res: dict = {split: {} for split in RUNS}
    for split, runs in RUNS.items():
        for run in runs:
            if split == "test":
                if not all((PROBE / p).is_dir() for p in run.split("+")):
                    print("skip (missing):", run)
                    continue
                res[split][run.split("+")[0].removesuffix("_test16")] = summarize(run, split)
            else:
                res[split][run] = summarize(run, split)
    for split, runs in res.items():
        for run, s in runs.items():
            brief = {g: s[g] for g in ("all", "minigrid", "arcade", "other") if g in s}
            print(split, run, json.dumps(brief), "compile", s["compile_rate"], "copy", s["copy_rate"])
    (ROOT / "scripts" / "paper" / "offline_metrics.json").write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
