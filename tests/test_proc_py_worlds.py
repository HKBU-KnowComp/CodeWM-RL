"""Unit tests for the multi-mechanism procedural Python world generator."""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from codewm_rl.diff_summary import summarize_transitions
from codewm_rl.factored_py import eval_outcome_phase, eval_state_phase
from codewm_rl.proc_py_worlds import (
    BANNED_SUBSTRINGS,
    FAMILIES,
    collect_world_episodes,
    generate_world,
)


def test_all_six_families_exact_and_summarizable():
    for fam in FAMILIES:
        for idx in range(4):
            w = generate_world(fam, idx, seed=7)
            rows = collect_world_episodes(w, list(range(6)), steps=50, rng_seed=idx)
            assert len(rows) > 10, f"{w.world_id} produced too few rows"
            sa = eval_state_phase(w.state_code, rows, "disc")
            assert sa["compile_ok"] and sa["next_match"] == 1.0, (w.world_id, sa["feedback"])
            sb = eval_outcome_phase(w.state_code, w.outcome_code, rows, "disc")
            assert sb["compile_ok"] and sb["oracle_outcome_match"] == 1.0 and sb["e2e_all_match"] == 1.0, (
                w.world_id,
                sb["feedback"],
            )
            summary = summarize_transitions(w.env, rows)
            assert "STATE SCHEMA:" in summary and "ACTION-EFFECT DIFFS" in summary
            assert len(summary) < 16000, f"{w.world_id} summary too long: {len(summary)}"


def test_lang_mission_avoids_heldout_phrasings():
    seen_missions: set[str] = set()
    for idx in range(30):
        w = generate_world("lang_mission", idx, seed=0)
        for s in range(6):
            st = w.env["reset"](seed=s)
            m = st["mission"].lower()
            seen_missions.add(m)
            for banned in BANNED_SUBSTRINGS:
                assert banned not in m, f"Banned held-out phrasing {banned!r} found in {m!r}"
    assert len(seen_missions) >= 20
