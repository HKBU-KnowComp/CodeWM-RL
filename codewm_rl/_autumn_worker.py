#!/usr/bin/env python3.12
"""Persistent stdio worker bridging Python 3.10/3.11 callers to Autumn.cpp (cp312 wheel).

Protocol: one JSON object per line on stdin, one JSON object per line on stdout.
Commands:
  {"cmd": "load", "program": "<path>", "stdlib": "<path>", "seed": 0}
  {"cmd": "step", "action": "noop"|"left"|"right"|"up"|"down"|"click", "x": 0, "y": 0}
  {"cmd": "quit"}
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any

# Redirect C++ stdout (fd 1) to /dev/null while keeping a private pipe to the real stdout.
_REAL_OUT_FD = os.dup(1)
_DEVNULL_FD = os.open(os.devnull, os.O_WRONLY)
os.dup2(_DEVNULL_FD, 1)
_OUT = os.fdopen(_REAL_OUT_FD, "w", buffering=1, encoding="utf-8")

import MARA.autumn_cpp.interpreter_module as _autumn  # noqa: E402


def _render(interp) -> dict:
    raw = json.loads(interp.render_all())
    grid_size = int(raw.pop("GRID_SIZE", 16))
    objects: dict[str, list[list]] = {}
    for name, pts in raw.items():
        objects[name] = [
            [int(p["position"]["x"]), int(p["position"]["y"]), str(p["color"])]
            for p in pts
        ]
    return {"grid_size": grid_size, "background": str(interp.get_background()), "objects": objects}


def main() -> int:
    interps: dict[str, Any] = {}
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        cmd = req.get("cmd")
        if cmd == "quit":
            break
        slot = str(req.get("slot", "0"))
        if cmd == "load":
            prog = open(req["program"], encoding="utf-8").read()
            stdlib = open(req["stdlib"], encoding="utf-8").read()
            seed = int(req.get("seed", 0))
            interp = _autumn.Interpreter()
            interp.set_verbose(False)
            interp.run_script(prog, stdlib, "", seed)
            interps[slot] = interp
            _OUT.write(json.dumps({"ok": True, "render": _render(interp)}) + "\n")
        elif cmd == "step":
            interp = interps.get(slot)
            if interp is None:
                _OUT.write(json.dumps({"ok": False, "error": "not_loaded"}) + "\n")
                continue
            act = str(req.get("action", "noop"))
            if act in ("left", "right", "up", "down"):
                getattr(interp, act)()
            elif act == "click":
                interp.click(int(req.get("x", 0)), int(req.get("y", 0)))
            interp.step()
            _OUT.write(json.dumps({"ok": True, "render": _render(interp)}) + "\n")
        elif cmd == "close_slot":
            interps.pop(slot, None)
            _OUT.write(json.dumps({"ok": True}) + "\n")
        else:
            _OUT.write(json.dumps({"ok": False, "error": f"unknown cmd {cmd}"}) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
