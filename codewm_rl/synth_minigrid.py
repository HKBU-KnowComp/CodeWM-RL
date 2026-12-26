"""Synthetic MiniGrid tasks for training only (split.yaml: training_only_augmentation).

A task is a coldstart MiniGrid layout (its reset gives the grid, objects and agent)
with a mission and a reward/done rule drawn from BabyAI-style instruction families:
pick up, go to, open, put next to, two-step sequences, and carry to the goal. Each
family has several phrasings and two ways the episode can end. The dynamics are a
dsl-v2 program (the minigrid_core prelude plus the family's rule), and the same
program is the task's reference, so every task is deterministic and its reference
is exact by construction.

Spec: ``synth:<MiniGrid layout>/<family>/<phrasing>/<variant>``, e.g.
``synth:MiniGrid-PutNear-8x8-N3-v0/pickup/2/1``. The target objects of an episode are
chosen from that episode's objects with a seed-derived RNG, so the mission text
changes between episodes the way it does in MiniGrid.

Phrasings never reuse a mission template of an rl / test environment that is not
also a coldstart template (checked by tests/test_synth_minigrid.py).
"""

from __future__ import annotations

import random
import re
import zlib

SYNTH_VERSION = "synth-v1"
MOVABLE = ("key", "ball", "box")

# Placeholders are letters only so words() keeps them as single words.
C1, T1, C2, T2 = "qqcolone", "qqtypone", "qqcoltwo", "qqtyptwo"

PHRASES = {
    "pickup": ["pick up the {c1} {t1}", "grab the {c1} {t1}", "take the {c1} {t1}", "collect the {c1} {t1}",
               "find the {c1} {t1} and pick it up", "your task is to pick up the {c1} {t1}",
               "please take a {c1} {t1}", "lift the {c1} {t1}"],
    "goto": ["go to the {c1} {t1}", "walk to the {c1} {t1}", "stand next to the {c1} {t1}",
             "move next to the {c1} {t1}", "approach the {c1} {t1}", "head to the {c1} {t1} and stop there"],
    "open": ["open the {c1} door", "go and open the {c1} door", "please open the {c1} door",
             "make the {c1} door open", "your task is to open the {c1} door"],
    "putnext": ["put the {c1} {t1} next to the {c2} {t2}", "place the {c1} {t1} beside the {c2} {t2}",
                "drop the {c1} {t1} next to the {c2} {t2}", "set the {c1} {t1} down beside the {c2} {t2}",
                "move the {c1} {t1} so it is next to the {c2} {t2}"],
    "seq": ["{A}, then {B}", "first {A} and then {B}", "{B} after you {A}", "{A} and after that {B}"],
    "goal_carry": ["reach the goal while holding the {c1} {t1}", "bring the {c1} {t1} to the goal",
                   "carry the {c1} {t1} to the green square", "go to the goal with the {c1} {t1}"],
}
SUB = {"open": "open the {c} door", "pickup": "pick up the {c} {t}", "goto": "go to the {c} {t}"}
SEQ_PAIRS = [("open", "pickup"), ("open", "goto"), ("pickup", "open"), ("pickup", "goto"), ("open", "open")]
FAMILIES = list(PHRASES)


def parse(spec: str) -> tuple[str, str, int, int]:
    body = spec.split(":", 1)[1]
    base, family, phrase, variant = body.split("/")
    return base, family, int(phrase), int(variant)


def _rng(spec: str, seed: int) -> random.Random:
    return random.Random(zlib.crc32(f"{spec}#{seed}".encode()))


def _template(spec: str) -> tuple[str, tuple]:
    """Mission template with placeholders and, for seq, the (A, B) subgoal kinds."""
    _base, family, phrase, _variant = parse(spec)
    text = PHRASES[family][phrase]
    if family != "seq":
        return text, ()
    a, b = SEQ_PAIRS[zlib.crc32(spec.encode()) % len(SEQ_PAIRS)]
    sub_a = SUB[a].format(c=C1, t=T1)
    sub_b = SUB[b].format(c=C2, t=T2)
    return text.replace("{A}", sub_a).replace("{B}", sub_b), (a, b)


def _index(template: str) -> dict[str, int]:
    words = re.findall(r"[a-z]+", template.replace("{c1}", C1).replace("{t1}", T1)
                       .replace("{c2}", C2).replace("{t2}", T2).lower())
    return {p: words.index(p) for p in (C1, T1, C2, T2) if p in words}


def program(spec: str) -> dict:
    """The task's dsl-v2 program (dynamics and reference)."""
    _base, family, _phrase, variant = parse(spec)
    template, kinds = _template(spec)
    ix = _index(template)
    c1, t1 = f"w[{ix.get(C1)}]", f"w[{ix.get(T1)}]"
    c2, t2 = f"w[{ix.get(C2)}]", f"w[{ix.get(T2)}]"
    let = {"w": "words(mission)"}
    prog: dict = {"extends": "minigrid_core", "let": let}
    if family == "pickup":
        let["got"] = f"picked and ft == {t1} and fcol == {c1}"
        prog["reward"] = [{"if": "got", "then": "rew"}]
        prog["done"] = "got or timeout" if variant == 0 else "picked or timeout"
    elif family == "goto":
        prog["mem"] = {"target": {"init": f"find(objects, {t1}, {c1})"}}
        let["got"] = "a == 6 and mdist(target, x, y) == 1"
        prog["reward"] = [{"if": "got", "then": "rew"}]
        prog["done"] = "a == 6 or timeout" if variant == 0 else "got or timeout"
    elif family == "open":
        let["got"] = f"(opened or unlocked) and fcol == {c1}"
        prog["reward"] = [{"if": "got", "then": "rew"}]
        prog["done"] = "got or timeout" if variant == 0 else "opened or unlocked or timeout"
    elif family == "putnext":
        prog["mem"] = {"target": {"init": f"find(objects, {t2}, {c2})"}}
        let["got"] = f"dropped and ct == {t1} and ccol == {c1} and cdist(target, fx, fy) <= 1"
        prog["reward"] = [{"if": "got", "then": "rew"}]
        prog["done"] = "got or timeout" if variant == 0 else "dropped or timeout"
    elif family == "seq":
        conds = {"open": "(opened or unlocked) and fcol == {c}",
                 "pickup": "picked and ft == {t} and fcol == {c}",
                 "goto": "a == 6 and mdist(find(objects, {t}, {c}), x, y) == 1"}
        let["first"] = conds[kinds[0]].format(c=c1, t=t1)
        let["second"] = conds[kinds[1]].format(c=c2, t=t2)
        prog["mem"] = {"did_first": {"init": "False", "next": "did_first or first"}}
        prog["reward"] = [{"if": "second and did_first", "then": "rew"}]
        prog["done"] = "second or timeout" if variant == 0 else "(second and did_first) or timeout"
    elif family == "goal_carry":
        let["at_goal"] = "a == 2 and fc == 'G'"
        let["got"] = f"at_goal and ct == {t1} and ccol == {c1}"
        prog["reward"] = [{"if": "got", "then": "rew"}]
        prog["done"] = ("at_goal or (a == 2 and fc == 'L') or timeout" if variant == 0
                        else "got or (a == 2 and fc == 'L') or timeout")
    else:
        raise KeyError(family)
    for item in (prog.get("mem") or {}).values():
        # mem init sees only state keys, not let names
        item["init"] = item["init"].replace("w[", "words(mission)[")
    return prog


def _choose(spec: str, state: dict, rng: random.Random) -> dict | None:
    """Fill the mission placeholders from this episode's objects; None if the layout cannot."""
    _base, family, _phrase, _variant = parse(spec)
    _template_text, kinds = _template(spec)
    objs = state.get("objects") or []
    movable = [o for o in objs if o["t"] in MOVABLE]
    doors = [o for o in objs if o["t"] == "door"]
    pools = {"pickup": movable, "goto": objs, "open": doors}
    if family in ("pickup", "goto", "open"):
        pool = pools[family]
        if not pool:
            return None
        o = rng.choice(pool)
        return {"c1": o["c"], "t1": o["t"]}
    if family == "putnext":
        if len(movable) < 2:
            return None
        a, b = rng.sample(movable, 2)
        return {"c1": a["c"], "t1": a["t"], "c2": b["c"], "t2": b["t"]}
    if family == "goal_carry":
        if not movable or not any("G" in row for row in state.get("grid", [])):
            return None
        o = rng.choice(movable)
        return {"c1": o["c"], "t1": o["t"]}
    if family == "seq":
        first = pools[kinds[0]]
        second = pools[kinds[1]]
        if not first or not second:
            return None
        a = rng.choice(first)
        rest = [o for o in second if o is not a] or second
        b = rng.choice(rest)
        if kinds == ("open", "open") and len(doors) < 2:
            return None
        return {"c1": a["c"], "t1": a["t"], "c2": b["c"], "t2": b["t"]}
    raise KeyError(family)


def mission(spec: str, state: dict, seed: int) -> str | None:
    template, _ = _template(spec)
    fill = _choose(spec, state, _rng(spec, seed))
    if fill is None:
        return None
    text = template.replace(C1, "{c1}").replace(T1, "{t1}").replace(C2, "{c2}").replace(T2, "{t2}")
    return text.format(**fill)


def template_pattern(text: str) -> str:
    """A mission with colours and object types replaced, for comparing phrasings."""
    colours = "red|green|blue|purple|yellow|grey"
    types = "key|ball|box|door|goal|object"
    text = re.sub(rf"\b({colours})\b", "C", text.lower())
    return re.sub(rf"\b({types})s?\b", "T", text)


def make(spec: str) -> dict:
    """Env dict in the deepseek_code_wm_real.make_env format, v2 state."""
    from codewm_rl.env_adapter import make as adapt_make
    from codewm_rl.wm_dsl import Program

    base_name, family, _phrase, _variant = parse(spec)
    base = adapt_make("minigrid", base_name, state="v2")
    prog_spec = program(spec)
    holder: dict = {}

    def reset(seed=None):
        seed = int(seed if seed is not None else random.randrange(1 << 30))
        s = dict(base["reset"](seed=seed))
        text = mission(spec, s, seed)
        if text is None:
            raise ValueError(f"{spec}: layout seed {seed} has no objects for family {family}")
        s["mission"] = text
        if "prog" not in holder:
            holder["prog"] = Program(prog_spec, sorted(s))
            holder["prog"].fitted = True
        holder["prog"].reset(s)
        holder["state"] = s
        return dict(s)

    def step(a):
        ns, r, done = holder["prog"].step(holder["state"], int(a))
        holder["state"] = ns
        return dict(ns), float(r), bool(done)

    text = base["spec"].replace(f"MiniGrid {base_name}:", f"MiniGrid synthetic task on the {base_name} layout:", 1)
    return {"reset": reset, "step": step, "actions": base["actions"], "state_version": "v2", "spec": text}


def catalog(bases: list[str], seeds: range, per: int = 2, seed: int = 0) -> list[str]:
    """Task specs: for each layout and family that every seed supports, `per` phrasings
    (each with a random end variant)."""
    from codewm_rl.env_adapter import make as adapt_make

    rng = random.Random(seed)
    out = []
    for base_name in bases:
        base = adapt_make("minigrid", base_name, state="v2")
        states = [base["reset"](seed=s) for s in seeds]
        for family in FAMILIES:
            phrases = rng.sample(range(len(PHRASES[family])), min(per, len(PHRASES[family])))
            for ph in phrases:
                spec = f"synth:{base_name}/{family}/{ph}/{rng.randrange(2)}"
                if all(mission(spec, st, s) is not None for st, s in zip(states, seeds)):
                    out.append(spec)
    return out
