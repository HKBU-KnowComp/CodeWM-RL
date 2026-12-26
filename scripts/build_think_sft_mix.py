#!/usr/bin/env python3
"""Mix verified thinking traces into an existing SFT JSONL (traces upsampled, then shuffled)."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--traces", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--repeat", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    rows = [json.loads(line) for line in a.base.read_text().splitlines() if line.strip()]
    traces = [json.loads(line) for f in a.traces for line in f.read_text().splitlines() if line.strip()]
    assert all(t.get("thinking") for t in traces), "trace rows must carry thinking=True"
    mixed = rows + traces * a.repeat
    random.Random(a.seed).shuffle(mixed)
    a.out.write_text("\n".join(json.dumps(r) for r in mixed) + "\n")
    meta = {"base": str(a.base), "traces": [str(t) for t in a.traces], "n_base": len(rows), "n_traces": len(traces),
            "repeat": a.repeat, "total": len(mixed)}
    a.out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    print(meta)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
