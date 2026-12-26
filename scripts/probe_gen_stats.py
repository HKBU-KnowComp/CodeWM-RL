#!/usr/bin/env python
"""Generation-health stats for student probe dirs (thinking budget hits, truncation, empty code).

    python scripts/probe_gen_stats.py LABEL=DIR[,DIR] [LABEL=DIR ...]

Per arm, over all state/outcome turns in envs/*.json: mean think tokens, share of turns whose
think hit the configured budget, share truncated at max_new, share with no extracted code
(code_chars == 0, i.e. unclosed/missing fence), share not compiling, share of samples with no
final model (scored as 0), and the mean T_fit state / all-field match and hard-split all match.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from statistics import mean


def stats(dirs: list[Path]) -> dict[str, float]:
    turns: list[tuple[dict, bool]] = []
    finals: list[dict] = []
    budget = 0
    for d in dirs:
        budget = json.loads((d / "config.json").read_text()).get("think_budget", 0) or budget
        for f in sorted((d / "envs").glob("*.json")):
            j = json.loads(f.read_text())
            finals.append(j.get("final") or {})
            for t in (j.get("state_turns") or []) + (j.get("outcome_turns") or []):
                turns.append((t.get("meta") or {}, bool(t.get("compile_ok"))))
    n = len(turns) or 1
    return {
        "samples": len(finals),
        "no_final%": 100 * sum(not x for x in finals) / (len(finals) or 1),
        "turns": len(turns),
        "think_tok": mean(m.get("think_tokens", 0) for m, _ in turns) if turns else 0.0,
        "budget_hit%": 100 * sum(budget > 0 and m.get("think_tokens", 0) >= budget for m, _ in turns) / n,
        "trunc%": 100 * sum(bool(m.get("truncated")) for m, _ in turns) / n,
        "no_code%": 100 * sum(m.get("code_chars", 1) == 0 for m, _ in turns) / n,
        "no_compile%": 100 * sum(not ok for _, ok in turns) / n,
        "fit_state": mean(x.get("fit_state_match", 0.0) for x in finals) if finals else 0.0,
        "fit_all": mean(x.get("fit_all_match", 0.0) for x in finals) if finals else 0.0,
        "hard_all": mean(x.get("hard_all_match", 0.0) for x in finals) if finals else 0.0,
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    cols = None
    for arg in sys.argv[1:]:
        lbl, raw = arg.split("=", 1)
        s = stats([Path(x) for x in raw.split(",") if x])
        if cols is None:
            cols = list(s)
            print("| arm | " + " | ".join(cols) + " |")
            print("|---" * (len(cols) + 1) + "|")
        cells = [f"{v:.3f}" if k.startswith(("fit_", "hard_")) else f"{v:.1f}" if isinstance(v, float) else str(v) for k, v in s.items()]
        print(f"| {lbl} | " + " | ".join(cells) + " |")
