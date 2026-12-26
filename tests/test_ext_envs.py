"""Tests for the 6-environment external zero-shot transfer suite (`ext6`)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from codewm_rl.ext_envs import EXT6_ENVS, EXT_ROOT
from codewm_rl.probe_envs import BENCHMARKS, make_probe_env, probe_buffers

_EXT_AVAILABLE = (EXT_ROOT / "autumn" / "stdlib.sexp").exists() and (EXT_ROOT / "py311" / "minatar").exists()


def test_ext6_registered_in_benchmarks():
    assert "ext6" in BENCHMARKS
    assert BENCHMARKS["ext6"] == EXT6_ENVS
    assert len(EXT6_ENVS) == 6
    assert {s.split(":")[0] for s in EXT6_ENVS} == {"autumn", "minatar", "pddl"}


@pytest.mark.skipif(not _EXT_AVAILABLE, reason="External benchmark assets not staged under runs/ext_bench")
@pytest.mark.parametrize("spec", EXT6_ENVS)
def test_ext_env_deterministic_and_markovian(spec: str):
    env = make_probe_env(spec)
    assert isinstance(env["actions"], int) and env["actions"] >= 3
    assert isinstance(env["spec"], str) and len(env["spec"]) > 40

    # Re-resetting with the same seed and replaying the same action sequence gives identical traces.
    rng = np.random.default_rng(123)
    seq = [int(rng.integers(0, env["actions"])) for _ in range(25)]

    s1 = env["reset"](seed=7)
    trace1 = [s1]
    for a in seq:
        ns, r, d = env["step"](a)
        trace1.append((ns, float(r), bool(d)))
        if d:
            break

    s2 = env["reset"](seed=7)
    trace2 = [s2]
    for a in seq:
        ns, r, d = env["step"](a)
        trace2.append((ns, float(r), bool(d)))
        if d:
            break

    assert trace1 == trace2

    # Check Markov determinism across 4 short episodes.
    seen: dict[tuple[str, int], tuple[str, float, bool]] = {}
    for sd in range(4):
        s = env["reset"](seed=sd)
        for _ in range(30):
            a = int(rng.integers(0, env["actions"]))
            ns, r, d = env["step"](a)
            key = (json.dumps(s, sort_keys=True), a)
            val = (json.dumps(ns, sort_keys=True), round(float(r), 6), bool(d))
            if key in seen:
                assert seen[key] == val, f"Non-Markovian conflict on {spec}: {key}"
            seen[key] = val
            s = ns
            if d:
                break


@pytest.mark.skipif(not _EXT_AVAILABLE, reason="External benchmark assets not staged under runs/ext_bench")
def test_ext6_probe_buffers_smoke():
    for spec in ("autumn:7WWW9", "minatar:breakout", "pddl:hanoi"):
        env, kind, fit, fresh, _, _ = probe_buffers(spec, episodes=2, steps=15)
        assert kind == "disc"
        assert len(fit) > 0 and len(fresh) > 0
