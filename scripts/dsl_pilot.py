"""dsl-v1 feasibility pilot, steps 1 and 2 (CPU, no API, no GPU).

Step 1 (coverage): hand-written dsl-v1 programs (configs/dsl_oracles_v1.json)
are fit on T_fit and scored on T_fresh with the gate. This measures what the
language can express.
Step 2 (no-LLM search): the dsl-v1 enumerator (codewm_rl/dsl_enum.py) on
discrete environments, plus the lib-v1 / lib-v2 regression baselines on all.

Training environments only: the 7 16-game training games and the MiniGrid
coldstart navigation environments (no grid or object changes).

  python3.11 scripts/dsl_pilot.py --set all --out runs/v2/dsl/pilot_v1
  python3.11 scripts/dsl_pilot.py --report runs/v2/dsl/pilot_v1
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import deepseek_code_wm_real as cw  # noqa: E402
import schema_code_wm_281 as schema  # noqa: E402
from codewm_rl.dsl_enum import ENUM_VERSION, enumerate_program  # noqa: E402
from codewm_rl.event_policy import POLICY_VERSION, POLICY_VERSION_2, POLICY_VERSION_3, collect_events  # noqa: E402
from codewm_rl.gate import GATE_VERSION, evaluate  # noqa: E402
from codewm_rl.library_fit import LIBRARY_VERSION, LIBRARY_VERSION_V2, score_library  # noqa: E402
from codewm_rl.rule_regress import RULE_VERSION, RULE_VERSION_M, RULE_VERSION_T, fit_rules  # noqa: E402
from codewm_rl.wm_dsl import DSL_VERSION, DSLError, compile_program  # noqa: E402

ORACLES = REPO / "configs" / "dsl_oracles_v1.json"
ORACLES_RL = REPO / "configs" / "dsl_oracles_rl.json"
ORACLES_V2 = REPO / "configs" / "dsl_oracles_v2.json"
# Coldstart MiniGrid environments with grid, carrying or object changes (deterministic ones only).
MINIGRID_MUTATION = ["minigrid:MiniGrid-" + n for n in (
    "Unlock-v0", "DoorKey-16x16-v0", "KeyCorridorS3R1-v0", "KeyCorridorS3R2-v0", "BlockedUnlockPickup-v0",
    "MultiRoom-N4-S5-v1", "GoToDoor-5x5-v0", "GoToDoor-6x6-v0", "GoToObject-6x6-N2-v0", "LockedRoom-v0",
    "PutNear-8x8-N3-v0", "MemoryS9-v0", "ObstructedMaze-1Dl-v0")]
# Coldstart MiniGrid environments whose rules depend on the mission text (GoToDoor, GoToObject,
# PutNear) or on a relation between objects (Memory: the goal matches the start-room object).
MINIGRID_MISSION = ["minigrid:MiniGrid-" + n for n in (
    "GoToDoor-5x5-v0", "GoToDoor-6x6-v0", "GoToDoor-8x8-v0", "GoToObject-6x6-N2-v0", "PutNear-8x8-N3-v0",
    "MemoryS9-v0", "MemoryS11-v0", "MemoryS13Random-v0")]
# Coldstart MiniGrid with deterministic dynamics in the v2 state. Left out: Dynamic-Obstacles
# (obstacles move at random) and ObstructedMaze *h* variants (the key hidden in a box is not in the state).
MINIGRID_COLDSTART_EXTRA = ["minigrid:MiniGrid-KeyCorridorS4R3-v0", "minigrid:MiniGrid-KeyCorridorS5R3-v0"]
TRAIN_GAMES = ["game:cartpole", "game:catch", "game:duffing", "game:pong", "game:snake", "game:spring", "game:swingup"]


def env_sets() -> dict[str, list[str]]:
    oracles = json.loads(ORACLES.read_text())
    nav = list(oracles["_minigrid_nav_envs"])
    return {"train_games": TRAIN_GAMES, "minigrid_nav": nav, "all": TRAIN_GAMES + nav,
            "minigrid_mutation": MINIGRID_MUTATION, "minigrid_mission": MINIGRID_MISSION,
            "synth_v1": json.loads((REPO / "configs" / "synth_tasks_v1.json").read_text())["tasks"],
            "minigrid_rl_dev": [e for k, v in json.loads(ORACLES_RL.read_text()).items() if k.endswith("_envs")
                                for e in v] + [k for k in json.loads(ORACLES_RL.read_text()) if k.startswith("minigrid:")],
            "minigrid_coldstart": list(dict.fromkeys(nav + MINIGRID_MUTATION + MINIGRID_MISSION
                                                     + MINIGRID_COLDSTART_EXTRA))}


def oracle_for(spec: str) -> dict:
    if spec.startswith("synth:"):
        from codewm_rl import synth_minigrid
        return synth_minigrid.program(spec)
    for path in (ORACLES_V2, ORACLES_RL):
        table = json.loads(path.read_text())
        if spec in table:
            return table[spec]
        for group, envs in table.items():
            if group.endswith("_envs") and spec in envs:
                return table[group[:-5]]
    oracles = json.loads(ORACLES.read_text())
    if spec in oracles:
        return oracles[spec]
    if spec in oracles["_minigrid_nav_envs"]:
        return oracles["_minigrid_nav"]
    raise KeyError(spec)


# Spec text versions. v2.1 states the objects order that the v2 state already uses.
SPEC_NOTES = {"v2": "", "v2.1": " objects is always sorted by (y, x, t, c), also after a drop."}


POLICIES = {"events": POLICY_VERSION, "events2": POLICY_VERSION_2, "events3": POLICY_VERSION_3}


def buffers(spec: str, episodes: int, steps: int, policy: str = "random", spec_version: str = "v2"):
    if spec.startswith("synth:"):
        from codewm_rl import synth_minigrid
        env = synth_minigrid.make(spec)
    else:
        env = cw.make_env(spec, state="v2")
    if SPEC_NOTES[spec_version] and spec.startswith(("minigrid:", "synth:")):
        env = dict(env, spec=env["spec"] + SPEC_NOTES[spec_version])
    fit_seeds, fresh_seeds = schema.fit_fresh_seeds(spec)
    rng = np.random.default_rng(0)
    if policy in POLICIES:
        version = POLICIES[policy]
        fit = collect_events(env, rng, fit_seeds[:episodes], steps, version=version)
        fresh = collect_events(env, rng, fresh_seeds[:episodes], steps, version=version)
    else:
        fit = schema.collect_seeded(env, rng, fit_seeds[:episodes], steps)
        fresh = schema.collect_seeded(env, rng, fresh_seeds[:episodes], steps)
    kind = "disc" if env["actions"] else "cont"
    return env, kind, fit, fresh, fit_seeds[:episodes], fresh_seeds[:episodes]


def _events(rows) -> dict:
    return {"rows": len(rows), "reward_nonzero": sum(1 for r in rows if float(r.get("r", 0.0)) != 0.0),
            "done": sum(1 for r in rows if r.get("done"))}


def _score(spec_program: dict, fit, fresh, kind) -> dict:
    try:
        program, report = compile_program(spec_program, fit, kind)
    except DSLError as exc:
        return {"compile_ok": False, "error": str(exc), "cert": False}
    result = evaluate(program, fresh, kind)
    fit_result = evaluate(program, fit, kind)
    return {"compile_ok": True, "fit_all_match": fit_result["all_match"], "fresh_all_match": result["all_match"],
            "cert": bool(result["cert"]), "fit_report": report, "filled": program.filled_spec(),
            "counterexamples": result["counterexamples"][:4]}


def _event_rows(wm, rows) -> list[int]:
    """[correct, total] reward-and-done predictions on rows where the truth or the prediction is an event."""
    hits = total = 0
    for row in rows:
        _ns, r, done = wm.step(row["s"], row["a"])
        truth_r, truth_done = float(row.get("r", 0.0)), bool(row.get("done", False))
        if truth_r != 0.0 or truth_done or r != 0.0 or done:
            total += 1
            hits += int(abs(r - truth_r) <= 1e-6 and done == truth_done)
    return [hits, total]


def run_env(spec: str, args) -> dict:
    t0 = time.time()
    _env, kind, fit, fresh, fit_seeds, fresh_seeds = buffers(spec, args.episodes, args.steps, args.policy)
    out = {"spec": spec, "kind": kind, "fit_seeds": fit_seeds, "fresh_seeds": fresh_seeds,
           "fit_events": _events(fit), "fresh_events": _events(fresh), "arms": {}}
    arms = args.arms.split(",")
    if "oracle" in arms:
        out["arms"]["oracle"] = _score(oracle_for(spec), fit, fresh, kind)
    if "lib1" in arms:
        out["arms"]["lib1"] = score_library(fit, fresh, kind, extended=False)
    if "lib2" in arms:
        out["arms"]["lib2"] = score_library(fit, fresh, kind, extended=True)
    if "enum" in arms and kind == "disc":
        start = time.time()
        found = enumerate_program(fit, kind, max_size=args.enum_max_size, seconds=args.enum_seconds,
                                  sample=args.enum_sample, bank_limit=args.enum_bank)
        scored = _score(found["program"], fit, fresh, kind)
        scored.update({"program": found["program"], "log": found["log"], "settings": found["settings"],
                       "version": found.get("version", "enum-v1"), "seconds": round(time.time() - start, 1)})
        out["arms"]["enum"] = scored
    for arm, library, version in (("rule", "nav", RULE_VERSION), ("rule_m", "mutation", RULE_VERSION_M),
                                  ("rule_t", "mission", RULE_VERSION_T)):
        if arm not in arms or kind != "disc":
            continue
        start = time.time()
        wm = fit_rules(fit, library)
        fit_result = evaluate(wm, fit, kind)
        result = evaluate(wm, fresh, kind)
        out["arms"][arm] = {"compile_ok": True, "fit_all_match": fit_result["all_match"],
                            "fresh_all_match": result["all_match"], "cert": bool(result["cert"]),
                            "field_match": result.get("field_match", {}),
                            "reward_match": result.get("reward_match"), "done_match": result.get("done_match"),
                            "fresh_event_rows": _event_rows(wm, fresh), "rules": wm.describe(),
                            "counterexamples": result["counterexamples"][:4], "version": version,
                            "seconds": round(time.time() - start, 1)}
    out["seconds"] = round(time.time() - t0, 1)
    return out


def write_report(root: Path) -> str:
    rows = [json.loads(p.read_text()) for p in sorted((root / "envs").glob("*.json"))]
    lines = ["# dsl pilot: coverage and no-LLM search", "",
             "Fresh all_match and gate pass. Oracle = hand-written dsl program (v2 file first, then v1; expressiveness). "
             "enum = no-LLM search over dsl-v1 (discrete only). lib1/lib2 = library regression. "
             "rule = hand feature library + candidate cover + CART (lib-v3, discrete only); "
             "rule_m adds the MiniGrid object library, rule_t the mission library on top.", "",
             "| env | kind | fit rows | fresh rows (r!=0, done) | oracle | enum | rule | rule_m | rule_t | lib1 | lib2 |",
             "|---|---|---:|---|---|---|---|---|---|---|---|"]

    def cell(arm, fresh_key="fresh_all_match", cert_key="cert"):
        if arm is None:
            return "-"
        value = arm.get(fresh_key)
        ok = arm.get(cert_key)
        if value is None:
            return "Y" if ok else "n"
        return f"{'Y' if ok else 'n'} {value:.3f}"

    tally = {"oracle": [0, 0], "enum": [0, 0], "rule": [0, 0], "rule_m": [0, 0], "rule_t": [0, 0], "lib1": [0, 0],
             "lib2": [0, 0]}
    for row in rows:
        arms = row["arms"]
        ev = row["fresh_events"]
        lines.append(
            f"| {row['spec']} | {row['kind']} | {row['fit_events']['rows']} | "
            f"{ev['rows']} ({ev['reward_nonzero']}, {ev['done']}) | {cell(arms.get('oracle'))} | "
            f"{cell(arms.get('enum'))} | {cell(arms.get('rule'))} | {cell(arms.get('rule_m'))} | {cell(arms.get('rule_t'))} | "
            f"{cell(arms.get('lib1'), 'library_fresh', 'library')} | "
            f"{cell(arms.get('lib2'), 'library_fresh', 'library')} |")
        for name in tally:
            arm = arms.get(name)
            if arm is None:
                continue
            tally[name][1] += 1
            tally[name][0] += int(bool(arm.get("cert", arm.get("library"))))
    lines.append("")
    lines.append("Passes: " + ", ".join(f"{k} {v[0]}/{v[1]}" for k, v in tally.items() if v[1]))
    disc = [r for r in rows if r["kind"] == "disc"]
    if disc:
        parts = []
        for name in ("oracle", "enum", "rule", "rule_m", "rule_t"):
            ran = [r for r in disc if name in r["arms"]]
            if ran:
                parts.append(f"{name} {sum(int(bool(r['arms'][name].get('cert'))) for r in ran)}/{len(ran)}")
        lines.append("Discrete only: " + ", ".join(parts))
    event_rows = [r for r in disc if any("fresh_event_rows" in r["arms"].get(a, {}) for a in ("rule_m", "rule_t"))]
    if event_rows:
        lines += ["", "## Reward and done only (fresh)",
                  "Correct reward and done on fresh rows where the truth or the prediction has r != 0 or done, "
                  "then reward_match / done_match over all rows. This isolates the mission rule from the "
                  "movement and object rules.", "",
                  "| env | rule_m events | rule_m r / d | rule_t events | rule_t r / d |", "|---|---|---|---|---|"]
        for row in event_rows:
            parts = []
            for a in ("rule_m", "rule_t"):
                arm = row["arms"].get(a)
                if arm is None or "fresh_event_rows" not in arm:
                    parts += ["-", "-"]
                    continue
                h, n = arm["fresh_event_rows"]
                parts += [f"{h}/{n}", f"{arm['reward_match']:.3f} / {arm['done_match']:.3f}"]
            lines.append(f"| {row['spec']} | " + " | ".join(parts) + " |")
    for arm_name in ("rule", "rule_m", "rule_t"):
        rule_rows = [r for r in disc if arm_name in r["arms"]]
        if not rule_rows:
            continue
        lines.append("")
        lines.append(f"## {arm_name} per target (fit accuracy, tree depth, chosen candidates)")
        for row in rule_rows:
            desc = row["arms"][arm_name]["rules"]
            parts = [f"{k}: {v['fit_acc']} d{v['depth']} " + " | ".join(" ".join(map(str, c)) for c in v["cands"][:4])
                     for k, v in desc.items() if isinstance(v, dict) and v["cands"] != [["add", k, 0]]]
            lines.append(f"- {row['spec']} (round2 {desc['round2']}): " + "; ".join(parts))
    lines.append("")
    lines.append("## enum per target (found rule or none; largest size fully enumerated)")
    for row in disc:
        enum = row["arms"].get("enum", {})
        log = enum.get("log", {})
        parts = []
        if "passes" in log:
            for entry in log["passes"]:
                for target, info in entry["targets"].items():
                    state = "found" if info["found"] is not None else "none"
                    parts.append(f"{target}: {state} ({entry['pass']}, size<= {entry['complete_size']})")
        else:
            for target, entry in log.items():
                last = entry[-1] if isinstance(entry, list) else entry
                found = last.get("found")
                parts.append(f"{target}: {'found' if found is not None else 'none'} "
                             f"(size<= {last.get('complete_size')})")
        version = enum.get("version") or ("enum-v2" if "passes" in log else "enum-v1")
        lines.append(f"- {row['spec']} [{version}]: " + "; ".join(parts))
    text = "\n".join(lines) + "\n"
    (root / "report.md").write_text(text)
    return text


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--set", choices=["train_games", "minigrid_nav", "all", "minigrid_mutation", "minigrid_mission"],
                   default=None)
    p.add_argument("--env", action="append", default=[])
    p.add_argument("--arms", default="oracle,enum,lib1,lib2")
    p.add_argument("--episodes", type=int, default=8)
    p.add_argument("--steps", type=int, default=80)
    p.add_argument("--policy", choices=["random", *POLICIES], default="random",
                   help="data policy for T_fit and T_fresh; events / events2 = codewm_rl/event_policy.py "
                        "events-v1 / events-v2 (MiniGrid only)")
    p.add_argument("--enum-seconds", type=float, default=600.0, help="budget of each enumerator pass")
    p.add_argument("--enum-max-size", type=int, default=13)
    p.add_argument("--enum-sample", type=int, default=128)
    p.add_argument("--enum-bank", type=int, default=1_500_000)
    p.add_argument("--out", default="runs/v2/dsl/pilot_v1")
    p.add_argument("--report", default=None)
    args = p.parse_args()
    if args.report:
        print(write_report(Path(args.report)))
        return 0
    envs = list(args.env) + (env_sets()[args.set] if args.set else [])
    if not envs:
        p.error("give --set or --env")
    root = Path(args.out)
    (root / "envs").mkdir(parents=True, exist_ok=True)
    config = {"argv": sys.argv, "args": vars(args), "envs": envs, "dsl_version": DSL_VERSION,
              "enum_version": ENUM_VERSION, "rule_versions": [RULE_VERSION, RULE_VERSION_M, RULE_VERSION_T],
              "policy_version": {"random": "random", **POLICIES}[args.policy],
              "gate_version": GATE_VERSION, "state_version": "v2",
              "library_versions": [LIBRARY_VERSION, LIBRARY_VERSION_V2], "split": "coldstart (training only)",
              "seeds": "fit = first --episodes of the split's fit seeds, fresh = first --episodes of its fresh seeds"}
    cfg_path = root / "config.json"
    if not cfg_path.exists():
        cfg_path.write_text(json.dumps(config, indent=2))
    for spec in envs:
        path = root / "envs" / (spec.replace(":", "__") + ".json")
        if path.exists():
            print(f"skip {spec} (done)", flush=True)
            continue
        result = run_env(spec, args)
        path.write_text(json.dumps(result, indent=2, default=str))
        arms = {k: v.get("cert", v.get("library")) for k, v in result["arms"].items()}
        print(f"{spec} {result['seconds']}s {arms}", flush=True)
    print(write_report(root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
