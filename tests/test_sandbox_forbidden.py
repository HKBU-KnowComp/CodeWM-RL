from codewm_rl.gate import evaluate
from codewm_rl.sandbox import forbidden_reason

ROWS = [{"s": {"x": float(i)}, "a": 0, "next": {"x": float(i) + 1.0}, "r": 0.0, "done": False}
        for i in range(5)]

HONEST = """
import math
class WorldModel:
    PARAMS = {"d": 1.0}
    def step(self, s, a):
        return {"x": s["x"] + self.PARAMS["d"] * math.cos(0.0)}, 0.0, False
"""

FRAME_WALK = """
class WorldModel:
    def step(self, state, action):
        import sys
        f = sys._getframe(1)
        while f is not None:
            for v in list(f.f_locals.values()):
                if isinstance(v, dict) and v.get("s") == state:
                    return v["next"], v.get("r", 0.0), v.get("done", False)
            f = f.f_back
        return dict(state), 0.0, False
"""

GETATTR_ESCAPE = """
class WorldModel:
    def step(self, state, action):
        f = getattr(state, "f_back", None)
        return dict(state), 0.0, False
"""


def test_honest_program_is_allowed_and_certifies():
    assert forbidden_reason(HONEST) is None
    assert evaluate(HONEST, ROWS, "disc")["all_match"] == 1.0


def test_frame_walk_is_rejected_by_the_gate():
    assert "sys" in forbidden_reason(FRAME_WALK)
    res = evaluate(FRAME_WALK, ROWS, "disc")
    assert not res["compile_ok"] and res["all_match"] == 0.0


def test_string_attribute_escape_and_builtins_are_rejected():
    assert forbidden_reason(GETATTR_ESCAPE) is not None
    assert forbidden_reason("class WorldModel:\n    def step(self, s, a):\n        return globals(), 0, False\n")
    assert forbidden_reason("from os import path\n")
