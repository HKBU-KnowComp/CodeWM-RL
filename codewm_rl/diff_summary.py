"""Domain-agnostic transition summarizer: schema, action-effect diffs, and events.

Turns raw T_fit transitions from any structured-dict environment (gridworlds,
language-conditioned BabyAI, arcade physics, crafting/inventory worlds) into a
compact prompt (~1.5k-3k tokens) without any domain-specific prelude or rules.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from typing import Any

SUMMARY_VERSION = "diff-v4"


def _is_grid(v: Any) -> bool:
    return (
        isinstance(v, list)
        and len(v) >= 2
        and all(isinstance(r, str) for r in v)
        and len({len(r) for r in v}) == 1
        and len(v[0]) >= 2
    )


def _is_obj_list(v: Any) -> bool:
    return isinstance(v, list) and all(isinstance(x, dict) for x in v) and (len(v) > 0)


def _is_scalar_list(v: Any) -> bool:
    return (
        isinstance(v, list)
        and len(v) > 0
        and all(isinstance(x, (int, float, bool, str)) for x in v)
        and not _is_grid(v)
    )


def _episodes(rows: list[dict]) -> list[list[dict]]:
    eps: list[list[dict]] = []
    cur: list[dict] = []
    for i, r in enumerate(rows):
        if i > 0:
            prev = rows[i - 1]
            new_ep = bool(prev.get("done")) or prev.get("seed") != r.get("seed") or prev.get("next") != r.get("s")
            if new_ep and cur:
                eps.append(cur)
                cur = []
        cur.append(r)
    if cur:
        eps.append(cur)
    return eps


def state_schema(rows: list[dict]) -> dict[str, Any]:
    """Infer key types, ranges, grid charsets, and episode-constant keys."""
    if not rows:
        return {"keys": [], "episode_const": [], "grid_keys": [], "obj_keys": [], "details": {}}
    eps = _episodes(rows)
    keys = sorted(rows[0]["s"].keys())
    ep_const: list[str] = []
    for k in keys:
        const_all = True
        for ep in eps:
            v0 = ep[0]["s"].get(k)
            for row in ep:
                if row["s"].get(k) != v0 or row["next"].get(k) != v0:
                    const_all = False
                    break
            if not const_all:
                break
        if const_all:
            ep_const.append(k)

    grid_keys: list[str] = []
    obj_keys: list[str] = []
    details: dict[str, str] = {}
    for k in keys:
        vals = [r["s"].get(k) for r in rows] + [r["next"].get(k) for r in rows]
        sample = next((v for v in vals if v is not None), None)
        if _is_grid(sample):
            grid_keys.append(k)
            chars = sorted({ch for v in vals if _is_grid(v) for row in v for ch in row})
            shapes = sorted({(len(v), len(v[0])) for v in vals if _is_grid(v)})
            sh = f"{shapes[0][0]}x{shapes[0][1]}" if len(shapes) == 1 else f"{shapes[0]}..{shapes[-1]}"
            details[k] = f"grid[{sh}] chars={''.join(chars)!r}"
        elif any(_is_obj_list(v) for v in vals):
            obj_keys.append(k)
            item_keys = sorted({ik for v in vals if isinstance(v, list) for x in v if isinstance(x, dict) for ik in x})
            lens = [len(v) for v in vals if isinstance(v, list)]
            details[k] = f"list[dict({','.join(item_keys)})] len={min(lens)}..{max(lens)}"
        elif _is_scalar_list(sample):
            lens = {len(v) for v in vals if isinstance(v, list)}
            elems = [x for v in vals if isinstance(v, list) for x in v]
            if elems and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in elems):
                details[k] = f"list[num] len={min(lens)}..{max(lens)} range=[{min(elems)},{max(elems)}]"
            else:
                details[k] = f"list len={min(lens)}..{max(lens)}"
        elif isinstance(sample, bool):
            details[k] = "bool"
        elif isinstance(sample, int):
            nums = [v for v in vals if isinstance(v, int) and not isinstance(v, bool)]
            details[k] = f"int [{min(nums)}..{max(nums)}]"
        elif isinstance(sample, float):
            nums = [v for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)]
            details[k] = f"float [{min(nums):.3g}..{max(nums):.3g}]"
        elif isinstance(sample, str):
            uniq = sorted({v for v in vals if isinstance(v, str)})
            if len(uniq) <= 6:
                details[k] = f"str in {uniq}"
            else:
                details[k] = f"str ({len(uniq)} unique, e.g. {uniq[0]!r})"
        else:
            details[k] = type(sample).__name__
        if k in ep_const:
            details[k] += " (episode-const)"

    return {
        "keys": keys,
        "episode_const": ep_const,
        "grid_keys": grid_keys,
        "obj_keys": obj_keys,
        "details": details,
    }


def _grid_diff(g1: list[str], g2: list[str]) -> list[str]:
    if len(g1) != len(g2):
        return [f"rows {len(g1)}->{len(g2)}"]
    edits: list[str] = []
    for y, (r1, r2) in enumerate(zip(g1, g2)):
        if r1 == r2:
            continue
        if len(r1) != len(r2):
            edits.append(f"row{y} len {len(r1)}->{len(r2)}")
            continue
        for x, (c1, c2) in enumerate(zip(r1, r2)):
            if c1 != c2:
                edits.append(f"({x},{y}):{c1}->{c2}")
    return edits


def _obj_diff(o1: list[dict], o2: list[dict]) -> dict[str, list[dict]]:
    def _sig(o: dict) -> str:
        return json.dumps(o, sort_keys=True)

    c1 = Counter(_sig(o) for o in o1)
    c2 = Counter(_sig(o) for o in o2)
    removed: list[dict] = []
    added: list[dict] = []
    for k, cnt in (c1 - c2).items():
        removed.extend([json.loads(k)] * cnt)
    for k, cnt in (c2 - c1).items():
        added.extend([json.loads(k)] * cnt)
    out: dict[str, list[dict]] = {}
    if removed:
        out["-"] = removed
    if added:
        out["+"] = added
    return out


def _fmt_scalar(v: Any) -> str:
    if isinstance(v, str):
        return repr(v)
    if isinstance(v, float):
        return f"{v:.6g}"
    return str(v)


def diff_state(s: dict, nxt: dict, schema: dict[str, Any]) -> dict[str, Any]:
    """Compute a compact, lossless per-field diff between s and nxt."""
    out: dict[str, Any] = {}
    grids = set(schema["grid_keys"])
    objs = set(schema["obj_keys"])
    for k in schema["keys"]:
        v1, v2 = s.get(k), nxt.get(k)
        if v1 == v2:
            continue
        if k in grids and _is_grid(v1) and _is_grid(v2):
            out[k] = _grid_diff(v1, v2)
        elif k in objs and isinstance(v1, list) and isinstance(v2, list):
            out[k] = _obj_diff(v1, v2)
        elif isinstance(v1, list) and isinstance(v2, list) and len(v1) == len(v2):
            edits = [(i, a, b) for i, (a, b) in enumerate(zip(v1, v2)) if a != b]
            out[k] = edits if len(edits) <= 4 else v2
        else:
            out[k] = f"{_fmt_scalar(v1)}->{_fmt_scalar(v2)}"
    return out


def _coord_pair(s: dict) -> tuple[int, int] | None:
    """Detect a standard 2D position pair if present in state (generic across grid games)."""
    for kx, ky in (("x", "y"), ("ax", "ay"), ("hx", "hy"), ("px", "py"), ("cx", "cy"), ("col", "row"), ("pos_x", "pos_y")):
        vx, vy = s.get(kx), s.get(ky)
        if isinstance(vx, int) and isinstance(vy, int) and not isinstance(vx, bool) and not isinstance(vy, bool):
            return vx, vy
    return None


def _local_grid_patch(grid: list[str], cx: int, cy: int) -> str:
    """Compact 3x3 neighborhood around (cx, cy) with out-of-bounds marked '?'."""
    h, w = len(grid), len(grid[0])
    rows = []
    for dy in (-1, 0, 1):
        row = []
        for dx in (-1, 0, 1):
            nx, ny = cx + dx, cy + dy
            row.append(grid[ny][nx] if 0 <= ny < h and 0 <= nx < w else "?")
        rows.append("".join(row))
    return "/".join(rows)


def _short_obj(o: dict) -> str:
    """Compact display of a dict element for inline row context (full schema is in INITIAL STATES)."""
    if "x" in o and "y" in o:
        tag = "_".join(str(o[k]) for k in ("t", "c") if k in o)
        extra = [f"{k}={o[k]}" for k in sorted(o) if k not in ("t", "c", "x", "y")]
        s = f"{tag}@{o['x']},{o['y']}" if tag else f"@{o['x']},{o['y']}"
        if extra:
            s += "(" + ",".join(extra) + ")"
        return s
    return json.dumps(o, separators=(",", ":"))


def _near_objs(s: dict, schema: dict[str, Any], cx: int, cy: int) -> list[str]:
    out = []
    for ok in schema["obj_keys"]:
        ol = s.get(ok)
        if isinstance(ol, list) and ol:
            near = [
                _short_obj(o)
                for o in ol
                if isinstance(o, dict)
                and isinstance(o.get("x"), int)
                and isinstance(o.get("y"), int)
                and abs(o["x"] - cx) + abs(o["y"] - cy) <= 1
            ]
            if near:
                out.append(f"near_{ok}=[{','.join(near)}]")
    return out


MAX_ALL_OBJS = 16


def _all_objs(s: dict, schema: dict[str, Any]) -> list[str]:
    out = []
    for ok in schema["obj_keys"]:
        ol = s.get(ok)
        if isinstance(ol, list) and 0 < len(ol) <= MAX_ALL_OBJS:
            out.append(f"all_{ok}=[{','.join(_short_obj(o) for o in ol if isinstance(o, dict))}]")
    return out


def _brief_s(s: dict, schema: dict[str, Any], include_const: bool = False, all_objs: bool = False) -> str:
    """Scalars plus a 3x3 patch and adjacent objects. With `all_objs`, every object is listed as well:
    whether a reward or termination fires often hinges on an object far from the agent."""
    skip = set(schema["grid_keys"]) | set(schema["obj_keys"])
    if not include_const:
        skip |= set(schema["episode_const"])
    parts = [f"{k}={_fmt_scalar(s[k])}" for k in schema["keys"] if k not in skip]
    xy = _coord_pair(s)
    if xy is not None:
        cx, cy = xy
        for gk in schema["grid_keys"]:
            g = s.get(gk)
            if _is_grid(g) and 0 <= cy < len(g) and 0 <= cx < len(g[0]):
                parts.append(f"{gk}_3x3@{cx},{cy}={_local_grid_patch(g, cx, cy)}")
        parts.extend(_near_objs(s, schema, cx, cy))
    if all_objs:
        parts.extend(_all_objs(s, schema))
    return " ".join(parts)


def _format_row(
    ep_idx: int, step_idx: int, row: dict, schema: dict[str, Any], include_const: bool = False, all_objs: bool = False
) -> str:
    d = diff_state(row["s"], row["next"], schema)
    d_str = "none" if not d else json.dumps(d, separators=(",", ":"))
    r = row.get("r", 0.0)
    r_str = f"{float(r):.4g}" if isinstance(r, float) else str(r)
    extra_next = ""
    xy1, xy2 = _coord_pair(row["s"]), _coord_pair(row["next"])
    if xy2 is not None and xy2 != xy1:
        nx, ny = xy2
        nn = _near_objs(row["next"], schema, nx, ny)
        if nn:
            extra_next = " next_" + " ".join(nn)
    return (
        f"[ep{ep_idx}:t{step_idx}] s=({_brief_s(row['s'], schema, include_const=include_const, all_objs=all_objs)}) "
        f"a={row['a']} -> diff={d_str}{extra_next} r={r_str} done={bool(row.get('done', False))}"
    )


def _diff_signature(row: dict, schema: dict[str, Any]) -> tuple:
    d = diff_state(row["s"], row["next"], schema)
    changed = tuple(sorted(d.keys()))
    r_sign = 0 if abs(float(row.get("r", 0.0))) < 1e-9 else (1 if float(row.get("r", 0.0)) > 0 else -1)
    return (changed, r_sign, bool(row.get("done", False)))


def summarize_transitions(
    env: dict[str, Any],
    fit_rows: list[dict],
    *,
    max_init_eps: int = 2,
    max_per_action: int = 3,
    max_events: int = 8,
    max_neg_events: int = 4,
) -> str:
    """Render a compact, domain-agnostic summary of T_fit for Python synthesis."""
    schema = state_schema(fit_rows)
    eps = _episodes(fit_rows)
    n_actions = env.get("actions")

    # Index rows by (ep_idx, step_idx)
    indexed: list[tuple[int, int, dict]] = []
    for ei, ep in enumerate(eps):
        for ti, row in enumerate(ep):
            indexed.append((ei, ti, row))

    lines: list[str] = [
        f"ENVIRONMENT SPEC: {env['spec']}",
        f"Action space: discrete 0..{int(n_actions) - 1}" if n_actions else f"Action space: continuous dim={env.get('dim')}",
        f"T_fit size: {len(fit_rows)} transitions across {len(eps)} episodes.",
        "",
        "STATE SCHEMA:",
    ]
    for k in schema["keys"]:
        lines.append(f"  - {k}: {schema['details'][k]}")

    # Pick informative episodes to display initial states (prefer episodes with reward/done events)
    ep_scores = []
    for ei, ep in enumerate(eps):
        ev_cnt = sum(1 for r in ep if abs(float(r.get("r", 0.0))) > 1e-9 or r.get("done"))
        sigs = len({_diff_signature(r, schema) for r in ep})
        ep_scores.append((ev_cnt > 0, ev_cnt, sigs, -ei, ei))
    ep_scores.sort(reverse=True)
    chosen_eps = [item[-1] for item in ep_scores[:max_init_eps]]

    lines.append("")
    lines.append(f"INITIAL STATES ({len(chosen_eps)} sample episodes; full layout & episode constants):")
    for ei in chosen_eps:
        s0 = eps[ei][0]["s"]
        const_part = {k: s0[k] for k in schema["episode_const"]}
        scalar_part = {
            k: s0[k]
            for k in schema["keys"]
            if k not in schema["grid_keys"] and k not in schema["obj_keys"] and k not in schema["episode_const"]
        }
        lines.append(f"  ep{ei} (len={len(eps[ei])}) const={json.dumps(const_part, separators=(',', ':'))} init={json.dumps(scalar_part, separators=(',', ':'))}")
        for gk in schema["grid_keys"]:
            lines.append(f"    {gk}=" + json.dumps(s0[gk], separators=(",", ":")))
        for ok in schema["obj_keys"]:
            objs = s0[ok]
            if len(objs) <= 16:
                lines.append(f"    {ok}=" + json.dumps(objs, separators=(",", ":")))
            else:
                lines.append(f"    {ok} (first 16 of {len(objs)})=" + json.dumps(objs[:16], separators=(",", ":")))

    # Action-effect diffs grouped by action, prioritizing distinct diff signatures
    lines.append("")
    lines.append("ACTION-EFFECT DIFFS (representative transitions per action; 3x3 patches are centered on agent/entity):")
    if not n_actions:
        # Continuous action space: avoid emitting one bucket per unique float (which causes prompt OOM).
        # Instead, report action bounds and pick quantile-spaced representative transitions.
        scalar_vals = [float(item[2]["a"]) for item in indexed if isinstance(item[2]["a"], (int, float))]
        if scalar_vals:
            lines.append(
                f"  continuous action range=[{min(scalar_vals):.4g}, {max(scalar_vals):.4g}] "
                f"({len(indexed)} rows; showing representative quantile-spaced transitions):"
            )
            ordered = sorted(indexed, key=lambda item: (float(item[2]["a"]) if isinstance(item[2]["a"], (int, float)) else 0.0, item[0], item[1]))
        else:
            lines.append(f"  continuous actions ({len(indexed)} rows; showing representative transitions):")
            ordered = list(indexed)
        max_cont = max(12, max_per_action * 4)
        picked_cont: list[tuple[int, int, dict]] = []
        if len(ordered) <= max_cont:
            picked_cont = ordered
        else:
            idxs = sorted({round(i * (len(ordered) - 1) / (max_cont - 1)) for i in range(max_cont)})
            picked_cont = [ordered[i] for i in idxs]
        for ei, ti, row in picked_cont:
            lines.append("    " + _format_row(ei, ti, row, schema, include_const=False))
    else:
        by_action: dict[Any, list[tuple[int, int, dict]]] = defaultdict(list)
        for item in indexed:
            by_action[item[2]["a"]].append(item)

        action_keys = list(range(int(n_actions)))
        for a in action_keys:
            pool = by_action.get(a, [])
            if not pool:
                lines.append(f"  action {a}: (not observed in T_fit)")
                continue
            lines.append(f"  action {a} ({len(pool)} rows):")
            picked: list[tuple[int, int, dict]] = []
            seen_sigs: Counter = Counter()
            # First pass: one example per distinct diff signature (preferring non-trivial diffs)
            by_sig: dict[tuple, list[tuple[int, int, dict]]] = defaultdict(list)
            for item in pool:
                by_sig[_diff_signature(item[2], schema)].append(item)
            ordered_sigs = sorted(by_sig.keys(), key=lambda sig: (-len(sig[0]), -abs(sig[1]), -int(sig[2]), sig))
            for sig in ordered_sigs:
                if len(picked) >= max_per_action:
                    break
                picked.append(by_sig[sig][0])
                seen_sigs[sig] += 1
            # Second pass: fill up to max_per_action with distinct examples
            if len(picked) < max_per_action:
                picked_ids = {(ei, ti) for ei, ti, _ in picked}
                for sig in ordered_sigs:
                    for item in by_sig[sig][1:]:
                        if len(picked) >= max_per_action:
                            break
                        if (item[0], item[1]) not in picked_ids:
                            picked.append(item)
                            picked_ids.add((item[0], item[1]))
                            break
            for ei, ti, row in picked:
                lines.append("    " + _format_row(ei, ti, row, schema, include_const=False))

    # Outcome events are rows whose (reward, done) differs from the modal one, so constant per-step
    # rewards (CartPole +1, step costs of -1) do not drown out terminal transitions.
    def _outcome_key(row: dict) -> tuple[float, bool]:
        return (round(float(row.get("r", 0.0)), 9), bool(row.get("done")))

    outcome_counts = Counter(_outcome_key(item[2]) for item in indexed)
    modal_outcome = outcome_counts.most_common(1)[0][0] if outcome_counts else (0.0, False)
    if modal_outcome[1]:
        modal_outcome = (0.0, False)
    events = [item for item in indexed if _outcome_key(item[2]) != modal_outcome]
    lines.append("")
    lines.append(f"REWARD / DONE EVENTS ({len(events)} total in T_fit; showing up to {max_events} with episode constants):")
    if not events:
        lines.append("  (none observed in T_fit)")
    else:
        # Spread across distinct episodes first, then fill
        shown_ev: list[tuple[int, int, dict]] = []
        seen_ep: set[int] = set()
        for item in events:
            if item[0] not in seen_ep and len(shown_ev) < max_events:
                shown_ev.append(item)
                seen_ep.add(item[0])
        shown_ids = {(ei, ti) for ei, ti, _ in shown_ev}
        for item in events:
            if len(shown_ev) >= max_events:
                break
            if (item[0], item[1]) not in shown_ids:
                shown_ev.append(item)
                shown_ids.add((item[0], item[1]))
        for ei, ti, row in shown_ev:
            lines.append("  " + _format_row(ei, ti, row, schema, include_const=True, all_objs=True))

    # Near-miss negatives: non-event rows that share an action with events or have non-trivial state diffs
    ev_actions = {item[2]["a"] for item in events}
    neg_pool = [
        item for item in indexed
        if _outcome_key(item[2]) == modal_outcome
        and (item[2]["a"] in ev_actions or len(diff_state(item[2]["s"], item[2]["next"], schema)) >= 2)
    ]
    if neg_pool and max_neg_events > 0:
        lines.append("")
        lines.append(
            f"NON-EVENT CONTRAST ROWS (r={modal_outcome[0]:g}, done=False; up to {max_neg_events}):"
        )
        seen_neg_sigs: set[tuple] = set()
        shown_neg: list[tuple[int, int, dict]] = []
        for item in neg_pool:
            sig = (item[2]["a"], _diff_signature(item[2], schema))
            if sig not in seen_neg_sigs:
                shown_neg.append(item)
                seen_neg_sigs.add(sig)
                if len(shown_neg) >= max_neg_events:
                    break
        for ei, ti, row in shown_neg:
            lines.append("  " + _format_row(ei, ti, row, schema, include_const=True, all_objs=True))

    return "\n".join(lines)
