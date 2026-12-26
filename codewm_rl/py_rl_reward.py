"""Verifiable sandbox reward functions and GRPO advantage helpers for Python world models.

Provides deterministic, dense + binary verifiable rewards for:
  - Phase A (`StateModel`): compile + mean field accuracy + exact step match + exact bonus
  - Phase B (`OutcomeModel`): compile + reward/done match + joint outcome match + exact bonus
  - Turn-2 Counterexample Repair: base reward + improvement delta - verbatim-copy penalty

All rewards are bounded, smooth enough to avoid zero-gradient plateaus on hard
environments, and exact-match dominated so RL never games partial credit over 1.000.
"""

from __future__ import annotations

import ast
import math
from typing import Any

from codewm_rl.cont_param_fit import fit_state_constants
from codewm_rl.factored_py import eval_outcome_phase, eval_state_phase, extract_clean_python

RL_REWARD_VERSION = "py-rl-reward-v5"
STATE_REWARD_MODES = ("uniform", "macro", "macro_only", "effect_field", "effect")
OUTCOME_REWARD_MODES = ("uniform", "effect", "precision_effect")
PRECISION_HORIZON = 8


def _state_dense_basis(res: dict[str, Any], reward_mode: str) -> tuple[float, float]:
    next_match = float(res["next_match"])
    macro_action_match = float(res.get("macro_action_match", next_match))
    effect_macro_match = float(res.get("effect_macro_match", macro_action_match))
    fm = res.get("field_match") or {}
    mean_field = (sum(float(v) for v in fm.values()) / len(fm)) if fm else 0.0
    if reward_mode == "uniform":
        return 0.30 * mean_field + 0.40 * next_match, next_match
    if reward_mode == "macro":
        return 0.20 * mean_field + 0.20 * next_match + 0.30 * macro_action_match, macro_action_match
    if reward_mode == "macro_only":
        return 0.70 * macro_action_match, macro_action_match
    if reward_mode == "effect_field":
        return 0.20 * mean_field + 0.50 * effect_macro_match, effect_macro_match
    return 0.70 * effect_macro_match, effect_macro_match


def _outcome_dense_basis(res: dict[str, Any], reward_mode: str) -> tuple[float, float]:
    r_match = float(res.get("oracle_reward_match", 0.0))
    d_match = float(res.get("oracle_done_match", 0.0))
    o_match = float(res.get("oracle_outcome_match", 0.0))
    effect_outcome_match = float(res.get("effect_outcome_match", 0.0))
    if reward_mode == "uniform":
        return 0.20 * r_match + 0.20 * d_match + 0.30 * o_match, o_match
    if reward_mode == "precision_effect":
        per_ogrp = res.get("per_outcome_group_match") or {}
        quiet_acc = float(per_ogrp.get("quiet|live", o_match))
        basis = (quiet_acc ** PRECISION_HORIZON) * effect_outcome_match
        return 0.70 * basis, basis
    return 0.70 * effect_outcome_match, effect_outcome_match


def normalize_python_ast(code: str) -> str:
    """Canonical AST dump to detect verbatim or whitespace-only resubmissions."""
    clean = extract_clean_python(code).strip()
    if not clean:
        return ""
    try:
        return ast.dump(ast.parse(clean), include_attributes=False)
    except SyntaxError:
        return " ".join(clean.split())


def score_state_candidate(
    raw_text: str,
    fit: list[dict],
    kind: str = "disc",
    scales: dict[str, float] | None = None,
    *,
    fresh: list[dict] | None = None,
    truncated: bool = False,
    require_think_close: bool = False,
    prev_code: str | None = None,
    prev_match: float | None = None,
    cont_param_fit: bool = False,
    reward_mode: str = "macro",
) -> dict[str, Any]:
    """Score a Phase A StateModel completion using the exact sandbox verifier.

    `reward_mode` selects the dense term:
      - ``uniform``: every transition weighted equally (0.3 field + 0.4 next);
      - ``macro``: adds the mean accuracy over distinct actions in `T_fit`;
      - ``macro_only``: 0.7 macro action accuracy without field partial credit;
      - ``effect_field``: 0.2 field + 0.5 effect_macro (retains field partial credit);
      - ``effect``: all dense weight on the mean accuracy over (action, changes-state)
        groups, so neither frequent actions nor no-op presses of an action dominate.

    When `fresh` (unseen transitions from the same training env) is provided, dense reward
    and exact-match bonus use `min(fit, fresh)` so overfitting `T_fit` is not rewarded,
    while `feedback` remains strictly from `T_fit`.
    """
    if reward_mode not in STATE_REWARD_MODES:
        raise ValueError(f"unknown reward_mode {reward_mode!r}")
    if require_think_close and "</think>" not in (raw_text or ""):
        code = ""
    else:
        code = extract_clean_python(raw_text)
    fitted = False
    if cont_param_fit and kind == "cont" and code:
        code, fit_info = fit_state_constants(code, fit, scales=scales, max_rows=60, max_nfev=40)
        fitted = bool(fit_info.get("fitted"))
    res = eval_state_phase(code, fit, kind=kind, scales=scales)
    compile_ok = bool(res["compile_ok"])
    next_match = float(res["next_match"])
    macro_action_match = float(res.get("macro_action_match", next_match))
    effect_macro_match = float(res.get("effect_macro_match", macro_action_match))
    fm = res.get("field_match") or {}
    mean_field = (sum(float(v) for v in fm.values()) / len(fm)) if fm else 0.0
    exact_tau = 1.0 if kind == "disc" else 0.95
    exact_fit = bool(compile_ok and next_match >= exact_tau)

    dense_fit, basis_fit = _state_dense_basis(res, reward_mode)
    dense, basis, exact = dense_fit, basis_fit, exact_fit
    fresh_basis: float | None = None
    if fresh is not None:
        if compile_ok and fresh:
            res_fresh = eval_state_phase(code, fresh, kind=kind, scales=scales)
            dense_fresh, fresh_basis = _state_dense_basis(res_fresh, reward_mode)
            exact_fresh = bool(res_fresh["compile_ok"] and float(res_fresh["next_match"]) >= exact_tau)
        else:
            dense_fresh, fresh_basis, exact_fresh = 0.0, 0.0, False
        dense = min(dense_fit, dense_fresh)
        basis = min(basis_fit, fresh_basis)
        exact = bool(exact_fit and exact_fresh)
    reward = (0.10 if compile_ok else 0.0) + dense + (0.20 if exact else 0.0) - (0.10 if truncated else 0.0)

    copied = False
    delta = 0.0
    if prev_code is not None:
        if normalize_python_ast(code) == normalize_python_ast(prev_code):
            copied = True
            reward -= 0.25
        elif prev_match is not None and compile_ok:
            delta = basis - float(prev_match)
            if delta > 0.0:
                reward += 0.35 * delta

    return {
        "reward": round(float(reward), 6),
        "compile_ok": compile_ok,
        "next_match": next_match,
        "macro_action_match": macro_action_match,
        "effect_macro_match": effect_macro_match,
        "match_basis": basis,
        "fit_match_basis": basis_fit,
        "fresh_match_basis": fresh_basis,
        "per_group_match": res.get("per_group_match") or {},
        "mean_field": mean_field,
        "exact": exact,
        "fitted": fitted,
        "copied": copied,
        "delta": round(float(delta), 6),
        "code": code,
        "feedback": res.get("feedback", ""),
    }


def score_outcome_candidate(
    state_code: str | None,
    raw_text: str,
    fit: list[dict],
    kind: str = "disc",
    scales: dict[str, float] | None = None,
    *,
    fresh: list[dict] | None = None,
    truncated: bool = False,
    require_think_close: bool = False,
    prev_code: str | None = None,
    prev_match: float | None = None,
    reward_mode: str = "uniform",
) -> dict[str, Any]:
    """Score a Phase B OutcomeModel completion using the exact sandbox verifier.

    ``uniform`` weights every transition equally; ``effect`` puts all dense weight on the
    mean accuracy over (salient-reward, done) groups; ``precision_effect`` gates ``effect``
    by ``quiet_acc ** PRECISION_HORIZON`` so false-positive rewards on normal steps (which
    create planning mirages) are heavily penalized. With `fresh`, dense reward and exact
    bonus use `min(fit, fresh)` while `feedback` remains strictly from `T_fit`.
    """
    if reward_mode not in OUTCOME_REWARD_MODES:
        raise ValueError(f"unknown outcome reward_mode {reward_mode!r}")
    if require_think_close and "</think>" not in (raw_text or ""):
        code = ""
    else:
        code = extract_clean_python(raw_text)
    res = eval_outcome_phase(state_code, code, fit, kind=kind, scales=scales)
    compile_ok = bool(res["compile_ok"])
    r_match = float(res.get("oracle_reward_match", 0.0))
    d_match = float(res.get("oracle_done_match", 0.0))
    o_match = float(res.get("oracle_outcome_match", 0.0))
    effect_outcome_match = float(res.get("effect_outcome_match", 0.0))
    exact_tau = 1.0 if kind == "disc" else 0.95
    exact_fit = bool(compile_ok and o_match >= exact_tau)

    dense_fit, basis_fit = _outcome_dense_basis(res, reward_mode)
    dense, basis, exact = dense_fit, basis_fit, exact_fit
    fresh_basis: float | None = None
    if fresh is not None:
        if compile_ok and fresh:
            res_fresh = eval_outcome_phase(state_code, code, fresh, kind=kind, scales=scales)
            dense_fresh, fresh_basis = _outcome_dense_basis(res_fresh, reward_mode)
            exact_fresh = bool(res_fresh["compile_ok"] and float(res_fresh.get("oracle_outcome_match", 0.0)) >= exact_tau)
        else:
            dense_fresh, fresh_basis, exact_fresh = 0.0, 0.0, False
        dense = min(dense_fit, dense_fresh)
        basis = min(basis_fit, fresh_basis)
        exact = bool(exact_fit and exact_fresh)
    reward = (0.10 if compile_ok else 0.0) + dense + (0.20 if exact else 0.0) - (0.10 if truncated else 0.0)

    copied = False
    delta = 0.0
    if prev_code is not None:
        if normalize_python_ast(code) == normalize_python_ast(prev_code):
            copied = True
            reward -= 0.25
        elif prev_match is not None and compile_ok:
            delta = basis - float(prev_match)
            if delta > 0.0:
                reward += 0.35 * delta

    return {
        "reward": round(float(reward), 6),
        "compile_ok": compile_ok,
        "oracle_outcome_match": o_match,
        "effect_outcome_match": effect_outcome_match,
        "match_basis": basis,
        "fit_match_basis": basis_fit,
        "fresh_match_basis": fresh_basis,
        "per_outcome_group_match": res.get("per_outcome_group_match") or {},
        "oracle_reward_match": r_match,
        "oracle_done_match": d_match,
        "e2e_all_match": float(res.get("e2e_all_match", 0.0)),
        "exact": exact,
        "copied": copied,
        "delta": round(float(delta), 6),
        "code": code,
        "feedback": res.get("feedback", ""),
    }


def grpo_advantages(rewards: list[float], eps: float = 1e-4, min_spread: float = 0.0) -> list[float]:
    """Group-normalized GRPO advantages; all zeros if rewards have ~0 variance or a max-min
    spread below `min_spread` (std normalization would blow such noise up to unit scale)."""
    n = len(rewards)
    if n <= 1 or max(rewards) - min(rewards) < min_spread:
        return [0.0] * n
    mean = sum(rewards) / n
    var = sum((r - mean) ** 2 for r in rewards) / n
    std = math.sqrt(var)
    if std < 1e-6:
        return [0.0] * n
    return [(r - mean) / (std + eps) for r in rewards]
