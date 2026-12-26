#!/usr/bin/env python
"""Merge env-sharded probe dirs (e.g. *_dev14_p1 + *_dev14_p2) into one probe dir.

    python scripts/merge_probe_dirs.py OUT_DIR PART_DIR [PART_DIR ...]

envs/*.json are copied (a file present in two parts is an error); config.json is the
first part's config with the union of `envs` and a `merged_from` list (all other keys
must agree across parts, apart from `envs`/`argv`); report.md concatenates the
per-env table rows and sums the hard-gate footer counts.
"""

from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

FOOTER = re.compile(
    r"Hard-gate envs passed: (\d+)/(\d+); samples passed: (\d+)/(\d+); cost=\$([0-9.]+)"
)


def merge(out: Path, parts: list[Path]) -> None:
    (out / "envs").mkdir(parents=True, exist_ok=True)
    for part in parts:
        for f in sorted((part / "envs").glob("*.json")):
            dst = out / "envs" / f.name
            if dst.exists():
                raise SystemExit(f"duplicate env file {f.name} in {part}")
            shutil.copy2(f, dst)

    cfgs = [json.loads((p / "config.json").read_text()) for p in parts]
    merged = dict(cfgs[0])
    for p, c in zip(parts[1:], cfgs[1:]):
        diff = {k for k in set(c) | set(merged) if k not in ("envs", "argv") and c.get(k) != merged.get(k)}
        if diff:
            raise SystemExit(f"config mismatch vs {parts[0]} in {p}: {sorted(diff)}")
    merged["envs"] = [e for c in cfgs for e in c.get("envs", [])]
    merged["argv"] = [c.get("argv") for c in cfgs]
    merged["merged_from"] = [str(p) for p in parts]
    (out / "config.json").write_text(json.dumps(merged, indent=2) + "\n")

    header: list[str] = []
    rows: list[str] = []
    tot = [0, 0, 0, 0, 0.0]
    for part in parts:
        lines = (part / "report.md").read_text().splitlines()
        tbl = [i for i, ln in enumerate(lines) if ln.startswith("|")]
        if not header:
            header = lines[: tbl[0] + 2]
        rows += lines[tbl[0] + 2 : tbl[-1] + 1]
        for ln in lines:
            m = FOOTER.search(ln)
            if m:
                for i, g in enumerate(m.groups()):
                    tot[i] += float(g) if i == 4 else int(g)
    rows.sort()
    footer = (
        f"Hard-gate envs passed: {tot[0]}/{tot[1]}; samples passed: {tot[2]}/{tot[3]}; "
        f"cost=${tot[4]:.4f}"
    )
    merged_note = "Merged from: " + ", ".join(f"`{p.name}`" for p in parts)
    (out / "report.md").write_text("\n".join(header + rows + ["", footer, "", merged_note]) + "\n")


if __name__ == "__main__":
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    merge(Path(sys.argv[1]), [Path(a) for a in sys.argv[2:]])
