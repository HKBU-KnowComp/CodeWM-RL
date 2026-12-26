from codewm_rl.gate import evaluate, field_scales

WM = """
class WorldModel:
    def step(self, state, action):
        return {"x": state["x"] + state["v"], "v": state["v"] + 0.0005}, 0.0, False
"""


def _rows():
    rows = []
    for v in (-0.4, -0.0003, 0.0002, 0.5):
        s = {"x": 1.0, "v": v}
        rows.append({"s": s, "a": [0.0], "next": {"x": 1.0 + v, "v": v + 0.0004}, "r": 0.0, "done": False})
    return rows


def test_field_scales_is_range_over_s_and_next():
    scales = field_scales(_rows())
    assert abs(scales["v"] - (0.5004 + 0.4)) < 1e-9
    assert abs(scales["x"] - 0.9) < 1e-9


def test_v2_unchanged_and_v3_tolerates_zero_crossing():
    rows = _rows()
    v2 = evaluate(WM, rows, "cont")
    assert v2["gate_version"] == "v2"
    assert v2["all_match"] == 0.5
    v3 = evaluate(WM, rows, "cont", scales=field_scales(rows))
    assert v3["gate_version"] == "v3"
    assert v3["all_match"] == 1.0
    assert v3["field_match"] == {"x": 1.0, "v": 1.0}


def test_v3_still_rejects_errors_at_the_field_scale():
    rows = _rows()
    bad = WM.replace("+ 0.0005", "+ 0.01")
    assert evaluate(bad, rows, "cont", scales=field_scales(rows))["all_match"] == 0.0


def test_disc_ignores_scales():
    rows = [{"s": {"x": 0}, "a": 0, "next": {"x": 1}, "r": 0.0, "done": False}]
    code = "class WorldModel:\n    def step(self, s, a):\n        return {'x': 1.01}, 0.0, False\n"
    assert evaluate(code, rows, "disc", scales={"x": 100.0})["all_match"] == 0.0
