"""Per-action next-state accuracy of final StateModel programs on held-out MiniGrid transitions.

For every dev14 MiniGrid/BabyAI environment and every sample of a probe run, take the
state program selected by the probe (``final.state_turn``) and replay it on the held-out
events-v3 transitions used by the hard gate. Accuracy is split into navigation actions
and *effective* interaction transitions (pickup/drop/toggle whose true next state differs
from the current state); no-op interactions are reported separately.

Usage: python3.11 scripts/paper/per_action_accuracy.py runs/v2/py_probe/pygrpo3_dev14 [...]
"""

from __future__ import annotations

import contextlib
import copy
import io
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import regate  # noqa: E402
from paper_exclusions import is_excluded  # noqa: E402
from codewm_rl.factored_py import _call_with_timeout, _close, _episode_start, _load_class  # noqa: E402

INTERACT = {3: "pickup", 4: "drop", 5: "toggle"}

_rows_cache: dict[str, list[dict]] = {}


def hard_rows(spec: str) -> list[dict]:
    if spec not in _rows_cache:
        _rows_cache[spec] = regate.hard_fresh(spec, "events3", 40, 80, "v2.1", 3)
    return _rows_cache[spec]


def selected_state_code(rec: dict) -> str | None:
    turns = rec.get("state_turns") or []
    idx = (rec.get("final") or {}).get("state_turn")
    if idx is None or not turns:
        return None
    for t in turns:
        if t.get("turn") == idx:
            return t.get("code")
    return turns[min(int(idx), len(turns) - 1)].get("code")


def row_correct(code: str | None, rows: list[dict]) -> list[bool]:
    wm, _ = _load_class(code or "", ("StateModel", "WorldModel")) if code else (None, None)
    if wm is None:
        return [False] * len(rows)
    pred_fn = getattr(wm, "predict_state", None)
    if not callable(pred_fn):
        step_fn = getattr(wm, "step", None)
        if not callable(step_fn):
            return [False] * len(rows)
        pred_fn = lambda s, a: step_fn(s, a)[0]  # noqa: E731
    reset = getattr(wm, "reset", None)
    sink = io.StringIO()
    out = []
    for i, t in enumerate(rows):
        try:
            with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
                if callable(reset) and _episode_start(rows, i):
                    _call_with_timeout(reset, copy.deepcopy(t["s"]), seconds=1.0)
                pred = _call_with_timeout(pred_fn, copy.deepcopy(t["s"]), t["a"], seconds=1.0)
            out.append(bool(_close(pred, t["next"], "disc", {})))
        except Exception:
            out.append(False)
    return out


def group_of(t: dict) -> str:
    a = int(t["a"])
    if a not in INTERACT:
        return "nav"
    changed = any(t["next"].get(k) != v for k, v in t["s"].items() if k != "step")
    return INTERACT[a] + ("" if changed else "_noop")


def main(argv: list[str]) -> None:
    out_path = Path(ROOT, "scripts", "paper", "per_action_accuracy.json")
    run_dirs: list[str] = []
    exclude: set[str] = set()
    i = 0
    while i < len(argv):
        if argv[i] == "--out" and i + 1 < len(argv):
            out_path = Path(argv[i + 1])
            i += 2
        elif argv[i] == "--exclude" and i + 1 < len(argv):
            exclude.add(argv[i + 1])
            i += 2
        else:
            run_dirs.append(argv[i])
            i += 1
    out = {}
    for rd in run_dirs:
        hits: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        prog_pickup = []
        for f in sorted(Path(rd, "envs").glob("minigrid__*.json")):
            rec = json.loads(f.read_text())
            if is_excluded(rec["spec"]) or any(x in rec["spec"] for x in exclude):
                continue
            rows = hard_rows(rec["spec"])
            ok = row_correct(selected_state_code(rec), rows)
            ph = [0, 0]
            for t, c in zip(rows, ok):
                g = group_of(t)
                hits[g][0] += int(c)
                hits[g][1] += 1
                if g == "pickup":
                    ph[0] += int(c)
                    ph[1] += 1
            if ph[1]:
                prog_pickup.append(ph[0] / ph[1])
        summ = {g: {"acc": round(k / n, 4), "n": n} for g, (k, n) in sorted(hits.items()) if n}
        summ["programs_effective_pickup_ge_0.5"] = f"{sum(p >= 0.5 for p in prog_pickup)}/{len(prog_pickup)}"
        out[Path(rd).name] = summ
        print(Path(rd).name, json.dumps(summ))
    out_path.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
