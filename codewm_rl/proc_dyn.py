"""Procedural continuous systems for the no-spec online loop.

A ``proc:`` env is a 1- or 2-DOF system whose acceleration is a short sum of
library terms. The anonymous spec is the same sentence the 16-game loop uses.
Nothing in that sentence is an equation, a constant, a game name, or a term name.

Term sets that match a continuous game already in the benchmark are removed
before the hash split:

- ``{action, pos, vel}`` (spring)
- ``{action, pos, pos3, vel}`` (duffing)
- ``{action, sin, vel}`` (swing-up; the same set is the driven one-angle system)
- two copies of ``{action, sin, vel}`` (two joints driven by one action)

``pos**2 * vel`` and ``(1 - pos**2) * vel`` are not in the library. The step
function has no bounce and no state-dependent branch. When both degrees of
freedom include the plain action term, those two coefficients share a sign,
so the action is never applied with opposite signs.

``forms.json`` is the active split. ``forms_universe.json`` is the unfiltered
hash split and is left in place when a later generator version narrows it.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]

TERMS_1 = ("action", "action_cos", "const", "cos_vel", "drag", "pos", "pos3", "sin", "vel")
TERMS_2 = tuple(sorted(TERMS_1 + ("other_pos",)))
HARD_TERMS = frozenset({"action_cos", "cos_vel", "drag", "pos3"})
EXCLUDED_1 = frozenset({
    ("action", "pos", "vel"),
    ("action", "pos", "pos3", "vel"),
    ("action", "sin", "vel"),
})
EXCLUDED_2 = frozenset({
    (("action", "sin", "vel"), ("action", "sin", "vel")),
})
# Names that are a 16-game key, or one of the banned keys from the plan.
BANNED_NAMES = frozenset({
    "x", "xd", "th", "thd", "q", "v", "y", "q1", "q2", "v1", "v2", "bx", "by", "px",
})
NAME_POOL = (
    "u", "w", "p1", "z", "m", "n1", "b", "c1", "r", "s1",
    "f", "g1", "h", "j", "k1", "d1", "e1", "a1", "a2", "b1",
    "b2", "c2", "d2", "e2", "f1", "g2", "h1", "j1", "k2", "m1",
    "n2", "p2", "r1", "s2", "u1", "w1", "z1", "z2", "p3", "m2",
)
GAME_NAMES = (
    "cartpole", "catch", "duffing", "pong", "snake", "spring", "swingup",
    "bounce", "breakout", "flappy", "freeway", "invaders", "maze", "pendulum",
    "reacher", "vanderpol",
)
DT_TEXT = ("0.02", "0.05", "0.1")
REWARDS = ("neg_sq", "exp_neg_sq", "const")
DONE_LIMITS = (1.5, 2.0, 2.5, 3.0)
RANGES = {
    "const": (0.2, 1.5),
    "pos": (0.3, 2.2),
    "vel": (0.15, 1.2),
    "pos3": (0.25, 1.2),
    "sin": (0.4, 2.5),
    "cos_vel": (0.2, 1.2),
    "drag": (0.15, 0.8),
    "action": (0.4, 2.0),
    "action_cos": (0.3, 1.5),
    "other_pos": (0.2, 1.5),
}
DEFAULT_CFG = {
    "version": "v1",
    "frozen": False,
    "adjustments": 0,
    "min_hard": 0,
    "p_dof2": 0.5,
    "max_terms": 4,
    "coeff_scale": 1.0,
    "history": [],
}
SEED_BASE = {"cal": 20261023, "train": 20261111, "unseen": 20261024}


def proc_root() -> Path:
    override = os.environ.get("PROC_DYN_ROOT")
    if override:
        return Path(override)
    return REPO / "data" / "v2" / "proc_dyn"


def anonymous_spec(keys) -> str:
    """Same sentence as ``game:`` continuous envs. The name is always ``game``."""
    key_text = ", ".join(keys)
    return (
        "Deterministic environment named game. "
        f"State keys: {key_text}. "
        "Action is a continuous scalar in [-1, 1]. "
        "Reward and done must be inferred from the transitions."
    )


def spec_leaks(spec: str) -> list[str]:
    """Substrings that would give away a formula, a game, or the term library."""
    hits = []
    if "=" in spec:
        hits.append("=")
    low = spec.lower()
    for name in GAME_NAMES:
        if name in low:
            hits.append(name)
    for word in ("sin", "cos", "euler", "vanderpol", "abs", "dt", "params"):
        if word in low:
            hits.append(word)
    return hits


def _equations(library: tuple[str, ...]) -> list[tuple[str, ...]]:
    out = []
    for width in (2, 3, 4):
        out.extend(itertools.combinations(library, width))
    return out


def _form_key(dof: int, eqs: tuple[tuple[str, ...], ...]) -> str:
    body = "|".join("+".join(eq) for eq in eqs)
    return f"{dof}|{body}"


def iter_universe():
    """Every legal form key, then whether the hash puts it in train."""
    for eq in _equations(TERMS_1):
        if eq in EXCLUDED_1:
            continue
        key = _form_key(1, (eq,))
        yield key, _is_train(key)
    eqs = [eq for eq in _equations(TERMS_2)]
    for i, left in enumerate(eqs):
        for right in eqs[i:]:
            pair = (left, right)
            if pair in EXCLUDED_2:
                continue
            key = _form_key(2, pair)
            yield key, _is_train(key)


def _is_train(key: str) -> bool:
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % 10 < 8


def form_equations(key: str) -> list[tuple[str, ...]]:
    body = key.split("|", 1)[1]
    return [tuple(part.split("+")) for part in body.split("|")]


def hard_count(key: str) -> int:
    return sum(1 for eq in form_equations(key) for term in eq if term in HARD_TERMS)


def max_terms(key: str) -> int:
    return max(len(eq) for eq in form_equations(key))


def form_allowed(key: str, cfg: dict) -> bool:
    if max_terms(key) > int(cfg.get("max_terms", 4)):
        return False
    if hard_count(key) < int(cfg.get("min_hard", 0)):
        return False
    return True


_UNIVERSE: dict[str, dict] = {}


def ensure_universe(root: Path | None = None) -> dict:
    root = proc_root() if root is None else root
    root.mkdir(parents=True, exist_ok=True)
    path = root / "forms_universe.json"
    if path.is_file():
        key = str(path.resolve())
        cached = _UNIVERSE.get(key)
        if cached is not None:
            return cached
        data = json.loads(path.read_text(encoding="utf-8"))
        _UNIVERSE[key] = data
        return data
    train, unseen = [], []
    for key, keep in iter_universe():
        (train if keep else unseen).append(key)
    payload = {
        "hash": "sha256(form_key)[:8] as int, mod 10 < 8 -> train, else unseen",
        "library_1": list(TERMS_1),
        "library_2_extra": ["other_pos"],
        "hard_terms": sorted(HARD_TERMS),
        "excluded_1dof": ["1|" + "+".join(eq) for eq in sorted(EXCLUDED_1)],
        "excluded_2dof": [
            _form_key(2, pair) for pair in sorted(EXCLUDED_2)
        ],
        "forbidden_not_in_library": ["pos**2 * vel", "(1 - pos**2) * vel", "piecewise", "bounce"],
        "n_train": len(train),
        "n_unseen": len(unseen),
        "train_forms": train,
        "unseen_forms": unseen,
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    _UNIVERSE[str(path.resolve())] = payload
    return payload


def active_forms(cfg: dict, universe: dict) -> dict:
    train = [key for key in universe["train_forms"] if form_allowed(key, cfg)]
    unseen = [key for key in universe["unseen_forms"] if form_allowed(key, cfg)]
    return {
        "version": cfg["version"],
        "min_hard": cfg.get("min_hard", 0),
        "max_terms": cfg.get("max_terms", 4),
        "p_dof2": cfg.get("p_dof2", 0.5),
        "coeff_scale": cfg.get("coeff_scale", 1.0),
        "frozen": bool(cfg.get("frozen", False)),
        "n_train": len(train),
        "n_unseen": len(unseen),
        "train_ratio": (len(train) / (len(train) + len(unseen))) if (train or unseen) else None,
        "train_forms": train,
        "unseen_forms": unseen,
    }


def write_active_forms(cfg: dict, root: Path | None = None) -> dict:
    root = proc_root() if root is None else root
    universe = ensure_universe(root)
    payload = active_forms(cfg, universe)
    (root / "forms.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def load_cfg(root: Path | None = None) -> dict:
    root = proc_root() if root is None else root
    path = root / "generator.json"
    if not path.is_file():
        cfg = dict(DEFAULT_CFG)
        cfg["history"] = []
        root.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        write_active_forms(cfg, root)
        return cfg
    return json.loads(path.read_text(encoding="utf-8"))


def save_cfg(cfg: dict, root: Path | None = None) -> None:
    root = proc_root() if root is None else root
    root.mkdir(parents=True, exist_ok=True)
    (root / "generator.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    write_active_forms(cfg, root)


def bump_cfg(reason: str, measurement: dict, root: Path | None = None) -> dict:
    """One generator change. At most two. Archives the previous forms.json."""
    root = proc_root() if root is None else root
    cfg = load_cfg(root)
    if cfg.get("frozen"):
        raise RuntimeError("generator is frozen")
    if int(cfg.get("adjustments", 0)) >= 2:
        raise RuntimeError("already adjusted twice")
    previous = root / "forms.json"
    archive = root / f"forms_{cfg['version']}.json"
    if previous.is_file() and not archive.is_file():
        archive.write_text(previous.read_text(encoding="utf-8"), encoding="utf-8")
    nxt = dict(cfg)
    nxt["history"] = list(cfg.get("history") or [])
    nxt["history"].append({
        "from": cfg["version"],
        "reason": reason,
        "measurement": measurement,
        "cfg": {k: cfg[k] for k in ("min_hard", "p_dof2", "max_terms", "coeff_scale")},
    })
    if reason in ("baseline_easy", "teacher_high"):
        nxt["min_hard"] = int(cfg.get("min_hard", 0)) + 1
        nxt["p_dof2"] = min(1.0, float(cfg.get("p_dof2", 0.5)) + 0.25)
        nxt["coeff_scale"] = round(float(cfg.get("coeff_scale", 1.0)) * 1.25, 4)
    elif reason == "teacher_low":
        nxt["min_hard"] = 0
        nxt["p_dof2"] = 0.0
        nxt["max_terms"] = 3
        nxt["coeff_scale"] = round(min(float(cfg.get("coeff_scale", 1.0)), 0.7), 4)
    else:
        raise ValueError(reason)
    nxt["adjustments"] = int(cfg.get("adjustments", 0)) + 1
    nxt["version"] = f"v{nxt['adjustments'] + 1}"
    nxt["frozen"] = False
    save_cfg(nxt, root)
    return nxt


def freeze_cfg(note: str, root: Path | None = None) -> dict:
    root = proc_root() if root is None else root
    cfg = load_cfg(root)
    cfg["frozen"] = True
    cfg["freeze_note"] = note
    save_cfg(cfg, root)
    return cfg


def _signed(rng: np.random.Generator, lo: float, hi: float, scale: float) -> float:
    mag = float(rng.uniform(lo, hi)) * scale
    sign = -1.0 if rng.random() < 0.5 else 1.0
    return sign * mag


def _draw_once(form: str, rng: np.random.Generator, cfg: dict) -> dict:
    eqs = form_equations(form)
    scale = float(cfg.get("coeff_scale", 1.0))
    shared = None
    if len(eqs) == 2 and all("action" in eq for eq in eqs):
        shared = -1.0 if rng.random() < 0.5 else 1.0
    need = 2 * len(eqs)
    picked = [str(x) for x in rng.choice(NAME_POOL, size=need, replace=False)]
    pos = picked[0::2]
    vel = picked[1::2]
    built = []
    for eq in eqs:
        terms = []
        for term in eq:
            lo, hi = RANGES[term]
            if term == "action" and shared is not None:
                coef = shared * float(rng.uniform(lo, hi)) * scale
            else:
                coef = _signed(rng, lo, hi, scale)
            terms.append({"term": term, "coef": float(coef)})
        built.append(terms)
    reward = str(rng.choice(REWARDS))
    if rng.random() < 0.5:
        done = {"mode": "never"}
    else:
        done = {"mode": "abs", "limit": float(rng.choice(DONE_LIMITS))}
    return {
        "version": cfg["version"],
        "form": form,
        "dof": len(eqs),
        "pos": pos,
        "vel": vel,
        "eqs": built,
        "dt": str(rng.choice(DT_TEXT)),
        "integrator": "explicit" if rng.random() < 0.5 else "semi",
        "reward": reward,
        "done": done,
        "init": {"pos": [-1.0, 1.0], "vel": [-0.3, 0.3]},
    }


def _term_value(term: str, coef: float, pos: float, vel: float, action: float, other: float) -> float:
    if term == "const":
        return coef
    if term == "pos":
        return coef * pos
    if term == "vel":
        return coef * vel
    if term == "pos3":
        return coef * pos * pos * pos
    if term == "sin":
        return coef * math.sin(pos)
    if term == "cos_vel":
        return coef * math.cos(pos) * vel
    if term == "drag":
        return coef * vel * abs(vel)
    if term == "action":
        return coef * action
    if term == "action_cos":
        return coef * action * math.cos(pos)
    if term == "other_pos":
        return coef * other
    if term == "gauss":
        return coef * math.exp(-pos * pos)
    if term == "tanh":
        return coef * math.tanh(pos)
    if term == "rat":
        return coef * pos / (1.0 + pos * pos)
    raise ValueError(term)


def _eqs_now(rec: dict, state: dict, index: int) -> list:
    event = rec.get("event") or {}
    kind = event.get("kind")
    if kind == "mode" and abs(float(state[rec["pos"][index]])) > float(event["thresh"]):
        return rec["eqs_hi"][index]
    return rec["eqs"][index]


def _accelerate(rec: dict, state: dict, action: float) -> list[float]:
    acc = []
    for i in range(rec["dof"]):
        eq = _eqs_now(rec, state, i)
        pos = float(state[rec["pos"][i]])
        vel = float(state[rec["vel"][i]])
        other = float(state[rec["pos"][1 - i]]) if rec["dof"] == 2 else 0.0
        total = 0.0
        for term in eq:
            total += _term_value(term["term"], float(term["coef"]), pos, vel, action, other)
        acc.append(total)
    return acc


def _reward(kind: str, pos: list[float]) -> float:
    sq = 0.0
    for value in pos:
        sq += value * value
    if kind == "neg_sq":
        return -sq
    if kind == "exp_neg_sq":
        return math.exp(-sq)
    if kind == "const":
        return 1.0
    raise ValueError(kind)


def forward(rec: dict, state: dict, action) -> tuple[dict, float, bool]:
    """One deterministic step. `state` is not mutated."""
    if isinstance(action, (list, tuple, np.ndarray)):
        act = float(np.ravel(action)[0])
    else:
        act = float(action)
    pos_names = list(rec["pos"])
    vel_names = list(rec["vel"])
    dt = float(rec["dt"])
    event = rec.get("event") or {"kind": "none"}
    kind = event.get("kind", "none")
    acc = _accelerate(rec, state, act)
    old_pos = [float(state[name]) for name in pos_names]
    old_vel = [float(state[name]) for name in vel_names]
    stuck = False
    if kind == "stick":
        drive = abs(acc[0])
        if abs(old_vel[0]) < float(event["vstick"]) and drive < float(event["fstick"]):
            stuck = True
    if stuck:
        new_pos = list(old_pos)
        new_vel = [0.0 for _ in old_vel]
    elif rec["integrator"] == "explicit":
        new_pos = [old_pos[i] + dt * old_vel[i] for i in range(len(old_pos))]
        new_vel = [old_vel[i] + dt * acc[i] for i in range(len(old_vel))]
    elif rec["integrator"] == "semi":
        new_vel = [old_vel[i] + dt * acc[i] for i in range(len(old_vel))]
        new_pos = [old_pos[i] + dt * new_vel[i] for i in range(len(old_pos))]
    else:
        raise ValueError(rec["integrator"])
    if kind == "stick" and not stuck:
        mu = float(event["mu"])
        for i in range(len(new_vel)):
            if old_vel[i] > 0:
                new_vel[i] -= dt * mu
            elif old_vel[i] < 0:
                new_vel[i] += dt * mu
    if kind == "bounce":
        wall = float(event["wall"])
        rest = float(event["rest"])
        for i in range(len(new_pos)):
            if new_pos[i] > wall:
                new_pos[i] = wall - (new_pos[i] - wall)
                new_vel[i] = -rest * new_vel[i]
            elif new_pos[i] < -wall:
                new_pos[i] = -wall - (new_pos[i] + wall)
                new_vel[i] = -rest * new_vel[i]
    new_state = {}
    for i, name in enumerate(pos_names):
        new_state[name] = float(new_pos[i])
    for i, name in enumerate(vel_names):
        new_state[name] = float(new_vel[i])
    if kind == "counter":
        key = event["key"]
        bit = 1.0 if new_pos[0] * new_vel[0] < 0.0 else 0.0
        new_state[key] = float(state.get(key, 0.0)) + bit
    if kind == "cond":
        if abs(new_pos[0]) < float(event["reward_cut"]):
            reward = math.exp(-new_pos[0] * new_pos[0])
        else:
            reward = -1.0
        done = abs(new_pos[0]) > float(event["done_limit"]) and new_vel[0] > 0.0
    else:
        reward = float(_reward(rec["reward"], new_pos))
        limit = rec["done"].get("limit")
        done = False if limit is None else any(abs(value) > float(limit) for value in new_pos)
    return new_state, float(reward), bool(done)


def build_env(rec: dict) -> dict:
    pos_names = list(rec["pos"])
    vel_names = list(rec["vel"])
    init = rec["init"]
    event = rec.get("event") or {}
    count_key = event.get("key") if event.get("kind") == "counter" else None
    box = {"s": None}

    def reset(seed=None):
        if seed is None:
            raise ValueError("proc reset requires a seed")
        rng = np.random.default_rng(int(seed))
        state = {}
        lo_p, hi_p = init["pos"]
        lo_v, hi_v = init["vel"]
        for name in pos_names:
            state[name] = float(rng.uniform(lo_p, hi_p))
        for name in vel_names:
            state[name] = float(rng.uniform(lo_v, hi_v))
        if count_key:
            state[count_key] = 0.0
        box["s"] = state
        return dict(state)

    def step(action):
        new_state, reward, done = forward(rec, box["s"], action)
        box["s"] = new_state
        return dict(new_state), reward, done

    keys = sorted(reset(seed=0))
    spec = anonymous_spec(keys)
    return {
        "reset": reset,
        "step": step,
        "actions": None,
        "dim": 1,
        "scalar_action": True,
        "spec": spec,
        "state_version": "v2",
        "form": rec.get("form"),
        "generator_version": rec.get("version"),
    }


def stable(rec: dict) -> bool:
    """An episode in the loop is 80 steps. One exploding step makes least squares fail."""
    env = build_env(rec)
    rng = np.random.default_rng(0)
    try:
        for seed in range(8):
            env["reset"](seed=seed)
            for _ in range(80):
                nxt, reward, _done = env["step"](float(rng.uniform(-1.0, 1.0)))
                if not math.isfinite(reward):
                    return False
                for value in nxt.values():
                    if not math.isfinite(value) or abs(value) > 15.0:
                        return False
    except (OverflowError, ValueError):
        return False
    return True


def draw_record(form: str, seed: int, cfg: dict) -> dict:
    rng = np.random.default_rng(int(seed))
    for attempt in range(48):
        rec = _draw_once(form, rng, cfg)
        if stable(rec):
            rec["draw_seed"] = int(seed)
            rec["draw_attempts"] = attempt + 1
            return rec
    raise RuntimeError(f"unstable form {form} seed {seed}")


def _sample_form(rng: np.random.Generator, cfg: dict, forms: dict) -> str:
    one = [key for key in forms["train_forms"] if key.startswith("1|")]
    two = [key for key in forms["train_forms"] if key.startswith("2|")]
    if not one and not two:
        raise RuntimeError("no train forms for this generator version")
    want_two = float(rng.random()) < float(cfg.get("p_dof2", 0.5))
    if want_two and two:
        pool = two
    elif one:
        pool = one
    else:
        pool = two
    return pool[int(rng.integers(0, len(pool)))]


def _sample_unseen_form(rng: np.random.Generator, cfg: dict, forms: dict) -> str:
    """Same degree-of-freedom mix as train. The form list itself stays unseen."""
    one = [key for key in forms["unseen_forms"] if key.startswith("1|")]
    two = [key for key in forms["unseen_forms"] if key.startswith("2|")]
    if not one and not two:
        raise RuntimeError("no unseen forms for this generator version")
    want_two = float(rng.random()) < float(cfg.get("p_dof2", 0.5))
    if want_two and two:
        pool = two
    elif one:
        pool = one
    else:
        pool = two
    return pool[int(rng.integers(0, len(pool)))]


def env_file(spec: str, root: Path | None = None) -> Path:
    root = proc_root() if root is None else root
    body = spec.split(":", 1)[1]
    return root / "envs" / (body.replace(":", "_") + ".json")


def replace_if_unstable(spec: str, cfg: dict, split: str, root: Path | None = None) -> bool:
    """Archive a draw that blows up inside 80 steps and sample another one."""
    root = proc_root() if root is None else root
    rec = load_record(spec, root)
    if stable(rec):
        return False
    src = env_file(spec, root)
    archive = root / "envs_rejected" / src.name
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.is_file():
        archive.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    forms = active_forms(cfg, ensure_universe(root))
    rng = np.random.default_rng(int(rec.get("draw_seed") or 0) + 919)
    last_error = None
    for _ in range(8):
        form = _sample_unseen_form(rng, cfg, forms) if split == "unseen" else _sample_form(rng, cfg, forms)
        draw_seed = int(rng.integers(0, 2**31 - 1))
        try:
            new_rec = draw_record(form, draw_seed, cfg)
        except RuntimeError as exc:
            last_error = exc
            continue
        new_rec["stage"] = rec.get("stage")
        new_rec["index"] = rec.get("index")
        new_rec["form_split"] = split
        new_rec["replaced_unstable"] = src.name
        save_env(spec, new_rec, root)
        return True
    raise RuntimeError(f"could not restabilize {spec}: {last_error}")


def save_env(spec: str, rec: dict, root: Path | None = None) -> dict:
    root = proc_root() if root is None else root
    rec = dict(rec)
    rec["id"] = spec
    path = env_file(spec, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return json.loads(path.read_text(encoding="utf-8"))


def load_record(spec: str, root: Path | None = None) -> dict:
    path = env_file(spec, root)
    if not path.is_file():
        raise ValueError(spec)
    return json.loads(path.read_text(encoding="utf-8"))


def v4_root() -> Path:
    return REPO / "data" / "v2" / "proc_dyn_v4"


def make_proc_env(spec: str, root: Path | None = None) -> dict:
    if not spec.startswith("proc:"):
        raise ValueError(spec)
    if root is None and spec.startswith("proc:v4"):
        root = v4_root()
    return build_env(load_record(spec, root))


def make_indexed(stage: str, index: int, split: str, cfg: dict | None = None,
                 root: Path | None = None) -> str:
    """Create ``proc:{version}:{stage}:{index:04d}`` if it is not on disk yet."""
    root = proc_root() if root is None else root
    cfg = load_cfg(root) if cfg is None else cfg
    version = cfg["version"]
    spec = f"proc:{version}:{stage}:{index:04d}"
    path = env_file(spec, root)
    if path.is_file():
        return spec
    forms = active_forms(cfg, ensure_universe(root))
    version_index = int(str(version).lstrip("v") or "1")
    seed = SEED_BASE[stage] + version_index * 1_000_003 + index * 10007
    rng = np.random.default_rng(seed)
    last_error = None
    for _ in range(8):
        if split == "unseen":
            form = _sample_unseen_form(rng, cfg, forms)
        elif split == "train":
            form = _sample_form(rng, cfg, forms)
        else:
            raise ValueError(split)
        draw_seed = int(rng.integers(0, 2**31 - 1))
        try:
            rec = draw_record(form, draw_seed, cfg)
        except RuntimeError as exc:
            last_error = exc
            continue
        rec["stage"] = stage
        rec["index"] = int(index)
        rec["form_split"] = split
        save_env(spec, rec, root)
        return spec
    raise RuntimeError(f"could not draw {spec}: {last_error}")


def manifest_path(stage: str, version: str, root: Path | None = None) -> Path:
    root = proc_root() if root is None else root
    return root / "manifests" / f"{version}_{stage}.json"


def ensure_manifest(stage: str, n: int, split: str, cfg: dict | None = None,
                    root: Path | None = None) -> list[str]:
    root = proc_root() if root is None else root
    cfg = load_cfg(root) if cfg is None else cfg
    path = manifest_path(stage, cfg["version"], root)
    if path.is_file():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if len(existing["specs"]) >= n and existing.get("split") == split:
            return list(existing["specs"][:n])
        if existing.get("frozen_list"):
            raise RuntimeError(f"{path} is frozen at {len(existing['specs'])} specs")
    specs = []
    for index in range(n):
        specs.append(make_indexed(stage, index, split, cfg, root))
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": cfg["version"],
        "stage": stage,
        "split": split,
        "n": n,
        "seed_base": SEED_BASE[stage],
        "specs": specs,
        "frozen_list": stage == "unseen",
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return specs


def action_signs(rec: dict) -> list[float]:
    signs = []
    for eq in rec["eqs"]:
        for term in eq:
            if term["term"] == "action":
                signs.append(float(term["coef"]))
    return signs


# --- generator v4: out-of-library terms and events. v3 files stay where they are. ---

V4_BASE = ("action", "const", "pos", "vel")
V4_OUTLIB = ("gauss", "rat", "tanh")
V4_EVENTS = ("bounce", "cond", "counter", "mode", "stick")
V4_WALLS = (0.28, 0.36, 0.48)
V4_RESTS = (0.7, 1.0)
V4_THRESH = (0.3, 0.45, 0.7)
V4_VSTICK = (0.08, 0.15)
V4_FSTICK = (0.4, 0.9)
V4_MU = (0.3, 0.8)
V4_DEFAULT = {
    "version": "v4",
    "frozen": False,
    "adjustments": 0,
    "outlib_scale": 1.0,
    "drop_events": [],
    "history": [],
}


def v4_form_key(terms: tuple[str, ...], event: str) -> str:
    return "1|" + "+".join(terms) + "|" + event


def iter_v4_forms(cfg: dict | None = None):
    cfg = cfg or V4_DEFAULT
    dropped = set(cfg.get("drop_events") or [])
    for width_base in (1, 2):
        for base in itertools.combinations(V4_BASE, width_base):
            for extra in V4_OUTLIB:
                terms = tuple(sorted(base + (extra,)))
                if terms == ("action", "pos", "vel"):
                    continue
                for event in V4_EVENTS:
                    if event in dropped:
                        continue
                    key = v4_form_key(terms, event)
                    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
                    yield key, int(digest[:8], 16) % 10 < 8


def v4_forms(cfg: dict | None = None) -> dict:
    train, unseen = [], []
    for key, keep in iter_v4_forms(cfg):
        (train if keep else unseen).append(key)
    cfg = cfg or V4_DEFAULT
    return {
        "version": cfg["version"],
        "outlib_scale": cfg.get("outlib_scale", 1.0),
        "drop_events": list(cfg.get("drop_events") or []),
        "frozen": bool(cfg.get("frozen", False)),
        "n_train": len(train),
        "n_unseen": len(unseen),
        "train_forms": train,
        "unseen_forms": unseen,
        "library_out": ["exp(-x^2)", "tanh(x)", "x/(1+x^2)"],
        "events": [name for name in V4_EVENTS if name not in set(cfg.get("drop_events") or [])],
    }


def v4_load_cfg() -> dict:
    root = v4_root()
    path = root / "generator.json"
    if not path.is_file():
        cfg = dict(V4_DEFAULT)
        cfg["history"] = []
        root.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        (root / "forms.json").write_text(json.dumps(v4_forms(cfg), indent=2) + "\n", encoding="utf-8")
        return cfg
    return json.loads(path.read_text(encoding="utf-8"))


def v4_save_cfg(cfg: dict) -> None:
    root = v4_root()
    root.mkdir(parents=True, exist_ok=True)
    (root / "generator.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    (root / "forms.json").write_text(json.dumps(v4_forms(cfg), indent=2) + "\n", encoding="utf-8")


def _v4_coef(rng, term: str, scale: float, restoring: bool = False) -> float:
    table = {
        "const": (0.2, 0.8), "pos": (0.3, 1.2), "vel": (0.15, 0.6), "action": (0.4, 1.4),
        "gauss": (1.2, 2.8), "tanh": (1.2, 2.8), "rat": (1.0, 2.4),
    }
    lo, hi = table[term]
    if term in V4_OUTLIB:
        lo *= scale
        hi *= scale
    value = _signed(rng, lo, hi, 1.0)
    if restoring and term in ("pos", "vel"):
        value = -abs(value)
    return value


def _v4_event(kind: str, rng, count_key: str) -> dict:
    if kind == "bounce":
        return {"kind": "bounce", "wall": float(rng.choice(V4_WALLS)), "rest": float(rng.choice(V4_RESTS))}
    if kind == "mode":
        return {"kind": "mode", "thresh": float(rng.choice(V4_THRESH))}
    if kind == "stick":
        return {
            "kind": "stick",
            "vstick": float(rng.choice(V4_VSTICK)),
            "fstick": float(rng.choice(V4_FSTICK)),
            "mu": float(rng.choice(V4_MU)),
        }
    if kind == "counter":
        return {"kind": "counter", "key": count_key}
    if kind == "cond":
        return {"kind": "cond", "reward_cut": float(rng.choice(V4_THRESH)), "done_limit": float(rng.choice((0.7, 1.0, 1.3)))}
    raise ValueError(kind)


def _counter_mixes(rec: dict) -> bool:
    """The counter bit has to flip often enough that a smooth fit cannot round it away."""
    env = build_env(rec)
    hits = 0
    total = 0
    env["reset"](seed=0)
    key = rec["event"]["key"]
    for seed in range(4):
        state = env["reset"](seed=seed)
        prev = 0.0
        for _ in range(40):
            state, _reward, _done = env["step"](0.0)
            total += 1
            hits += int(float(state[key]) > prev)
            prev = float(state[key])
    rate = hits / total if total else 0.0
    return 0.2 <= rate <= 0.8


def v4_draw(form: str, seed: int, cfg: dict) -> dict:
    body, event_kind = form.split("|", 1)[1].rsplit("|", 1)
    terms = tuple(body.split("+"))
    scale = float(cfg.get("outlib_scale", 1.0))
    rng = np.random.default_rng(int(seed))
    for attempt in range(80):
        pos, vel = [str(x) for x in rng.choice(NAME_POOL, size=2, replace=False)]
        count_key = "k1" if "k1" not in (pos, vel) else "n1"
        restoring = event_kind == "counter"
        eqs = [[{"term": term, "coef": _v4_coef(rng, term, scale, restoring)} for term in terms]]
        rec = {
            "version": cfg["version"],
            "form": form,
            "dof": 1,
            "pos": [pos],
            "vel": [vel],
            "eqs": eqs,
            "dt": str(rng.choice(DT_TEXT)),
            "integrator": "explicit" if rng.random() < 0.5 else "semi",
            "reward": "neg_sq" if event_kind == "cond" else str(rng.choice(("neg_sq", "const"))),
            "done": {"mode": "never"},
            "event": _v4_event(event_kind, rng, count_key),
            "init": {"pos": [-0.18, 0.18], "vel": [-0.55, 0.55]},
        }
        if event_kind == "mode":
            other = [name for name in V4_OUTLIB if name not in terms][0]
            hi_terms = tuple(sorted(("vel", other)))
            rec["eqs_hi"] = [[{"term": term, "coef": _v4_coef(rng, term, scale, restoring)} for term in hi_terms]]
        if stable(rec) and (event_kind != "counter" or _counter_mixes(rec)):
            rec["draw_seed"] = int(seed)
            rec["draw_attempts"] = attempt + 1
            return rec
    raise RuntimeError(f"unstable v4 form {form}")


def v4_make_indexed(stage: str, index: int, split: str, cfg: dict | None = None) -> str:
    cfg = v4_load_cfg() if cfg is None else cfg
    spec = f"proc:{cfg['version']}:{stage}:{index:04d}"
    path = v4_root() / "envs" / f"{cfg['version']}_{stage}_{index:04d}.json"
    if path.is_file():
        return spec
    forms = v4_forms(cfg)
    pool = forms["train_forms"] if split == "train" else forms["unseen_forms"]
    if not pool:
        raise RuntimeError(f"no v4 {split} forms")
    version_index = int(str(cfg["version"]).lstrip("v") or "4")
    seed = SEED_BASE.get(stage, 20261023) + 50_000_000 + version_index * 1_000_003 + index * 10007
    rng = np.random.default_rng(seed)
    rec = None
    last_error = None
    for _ in range(16):
        form = pool[int(rng.integers(0, len(pool)))]
        try:
            rec = v4_draw(form, int(rng.integers(0, 2**31 - 1)), cfg)
            break
        except RuntimeError as exc:
            last_error = exc
    if rec is None:
        raise RuntimeError(f"could not draw {spec}: {last_error}")
    rec["stage"] = stage
    rec["index"] = int(index)
    rec["form_split"] = split
    save_env(spec, rec, v4_root())
    return spec
