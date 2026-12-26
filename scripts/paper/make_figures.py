"""Closed-loop control statistics and the test-set control figure.

Reads runs/v2/control/*/results.json, recomputes per-episode success with the rule used by
scripts/eval_wm_control.py, and reports group means (stored with 95% confidence intervals from a
two-stage paired bootstrap; the figure shows means only) (resample environments, then evaluation seeds within each
environment; the same resampled seeds are used for every policy).

The test set is the union of the original 16 environments (14 with discrete actions) and the
6 BabyAI environments added after all rewards and checkpoints were frozen, minus
paper_exclusions.EXCLUDED_ENVS (19 discrete-action environments).

Outputs scripts/paper/control_stats.json and $CODEWM_PAPER_ASSETS/fig_test16_control.pdf
(default: outputs/figures/fig_test16_control.pdf).

Usage: python3 scripts/paper/make_figures.py
       REVISED=1 python3 scripts/paper/make_figures.py   # revised-planner test figure
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PAPER_ASSETS = Path(os.environ.get("CODEWM_PAPER_ASSETS", str(ROOT / "outputs" / "figures")))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_wm_control import _episode_success  # noqa: E402
from paper_exclusions import is_excluded  # noqa: E402

CTRL = ROOT / "runs" / "v2" / "control"
B = 10000

# Unified test16 sources (all evaluated on the exact same 14 discrete envs and 10 seeds).
# Missing policy on an env (e.g., base4b_gifmcts failed to compile on GoToObject-8x8) counts as 0% success.
TEST16_SOURCES = [
    ("random",            "Random",            "reward_ablation_test16",    "random"),
    ("base4b",            "Base 4B",           "test16_search_baselines",   "base4b"),
    ("base4b_worldcoder", "Base+WorldCoder",   "test16_search_baselines",   "base4b_worldcoder"),
    ("base4b_gifmcts",    "Base+GIF-MCTS",     "test16_search_baselines",   "base4b_gifmcts"),
    ("sft3",              "SFT",               "reward_ablation_test16",    "sft3"),
    ("sft3_gifmcts",      "SFT+GIF-MCTS",      "test16_search_rev",         "sft3_gifmcts"),
    ("uniform_s0",        "GRPO unif. s0",     "reward_ablation_test16",    "uniform_s0"),
    ("uniform_s1",        "GRPO unif. s1",     "reward_ablation_test16",    "uniform_s1"),
    ("uniform_s2",        "GRPO unif. s2",     "reward_ablation_test16_w3", "uniform_s2"),
    ("macro_s0",          "GRPO macro s0",     "reward_ablation_test16",    "macro_s0"),
    ("macro_s1",          "GRPO macro s1",     "reward_ablation_test16",    "macro_s1"),
    ("macro_s2",          "GRPO macro s2",     "reward_ablation_test16_w3", "macro_s2"),
    ("macro_only_s0",     "GRPO mac.-only s0", "reward_ablation_test16_w3", "macro_only_s0"),
    ("effect_field_s0",   "GRPO eff.+fld s0",  "reward_ablation_test16_w3", "effect_field_s0"),
    ("grpo3_gifmcts",     "GRPO mac.+MCTS",    "test16_search_baselines",   "grpo3_gifmcts"),
    ("effect_s0",         "GRPO eff. s0",      "reward_ablation_test16",    "effect_s0"),
    ("effect_s1",         "GRPO eff. s1",      "reward_ablation_test16",    "effect_s1"),
    ("effect_s2",         "GRPO eff. s2",      "reward_ablation_test16_w3", "effect_s2"),
    ("sft3_prec_opt",     "SFT (prec-opt)",    "decoupled_effect_test16_effect_prec_opt", "sft3"),
    ("decoupled_s0",      "CodeWM-RL s0",      "decoupled_effect_test16_effect_prec_opt", "decoupled_effect_s0"),
    ("decoupled_s1",      "CodeWM-RL s1",      "decoupled_effect_test16_effect_prec_opt", "decoupled_effect_s1"),
    ("decoupled_s2",      "CodeWM-RL s2",      "decoupled_effect_test16_effect_prec_opt", "decoupled_effect_s2"),
    ("effect_s0_gifmcts", "GRPO eff.+MCTS",    "test16_search_rev",         "effect_s0_gifmcts"),
    ("teacher",           "Teacher 671B",      "test16_final",              "teacher"),
]

DEV14_SOURCES = [
    ("random",          "Random",            "reward_ablation",          "random"),
    ("sft3",            "SFT",               "reward_ablation",          "sft3"),
    ("sft3_prec_opt",   "SFT (prec-opt)",    "decoupled_effect_dev14_effect_prec_opt", "sft3"),
    ("uniform_s0",      "GRPO unif. s0",     "reward_ablation",          "uniform_s0"),
    ("uniform_s1",      "GRPO unif. s1",     "reward_ablation",          "uniform_s1"),
    ("uniform_s2",      "GRPO unif. s2",     "reward_ablation_dev14_w3", "uniform_s2"),
    ("macro_s0",        "GRPO macro s0",     "reward_ablation",          "macro_s0"),
    ("macro_s1",        "GRPO macro s1",     "reward_ablation",          "macro_s1"),
    ("macro_s2",        "GRPO macro s2",     "reward_ablation_dev14_w3", "macro_s2"),
    ("macro_only_s0",   "GRPO mac.-only s0", "reward_ablation_dev14_w3", "macro_only_s0"),
    ("effect_field_s0", "GRPO eff.+fld s0",  "reward_ablation_dev14_w3", "effect_field_s0"),
    ("effect_s0",       "GRPO eff. s0",      "reward_ablation",          "effect_s0"),
    ("effect_s1",       "GRPO eff. s1",      "reward_ablation",          "effect_s1"),
    ("effect_s2",       "GRPO eff. s2",      "reward_ablation_dev14_w3", "effect_s2"),
    ("decoupled_s0",    "CodeWM-RL s0",      "decoupled_effect_dev14_effect_prec_opt", "decoupled_effect_s0"),
    ("decoupled_s1",    "CodeWM-RL s1",      "decoupled_effect_dev14_effect_prec_opt", "decoupled_effect_s1"),
    ("decoupled_s2",    "CodeWM-RL s2",      "decoupled_effect_dev14_effect_prec_opt", "decoupled_effect_s2"),
    ("teacher",         "Teacher 671B",      "dev14_grpo1_vs_teacher",   "teacher"),
]

REV_T16 = "rev_revbase_test16_effect_prec_opt"
REV_C6 = "rev_revbase_confirm6_effect_prec_opt"
REV_DEC_T16 = "rev_dabl_ue_test16_effect_prec_opt"
REV_DEC_C6 = "rev_dabl_ue_confirm6_effect_prec_opt"
_REV_KEYS = ["random", "base4b", "base4b_worldcoder", "base4b_gifmcts", "sft3", "sft3_gifmcts",
             "uniform_s0", "uniform_s1", "uniform_s2", "macro_s0", "macro_s1", "macro_s2",
             "macro_only_s0", "effect_field_s0", "grpo3_gifmcts", "effect_s0", "effect_s1", "effect_s2",
             "effect_s0_gifmcts", "teacher"]
_GIF3_KEYS = ["macro_s1_gifmcts", "macro_s2_gifmcts", "effect_s1_gifmcts", "effect_s2_gifmcts"]
REV_TEST16_SOURCES = [(k, k, REV_T16, k) for k in _REV_KEYS] + [
    (f"decoupled_s{i}", f"CodeWM-RL s{i}", REV_DEC_T16, f"codewm_s{i}") for i in range(3)] + [
    (k, k, "rev_gif3_test16_effect_prec_opt", k) for k in _GIF3_KEYS]
REV_CONFIRM6_SOURCES = [(k, k, REV_C6, k) for k in _REV_KEYS] + [
    (f"decoupled_s{i}", f"CodeWM-RL s{i}", REV_DEC_C6, f"codewm_s{i}") for i in range(3)] + [
    (k, k, "rev_gif3_confirm6_effect_prec_opt", k) for k in _GIF3_KEYS]
# GIF-MCTS on the three training runs of each GRPO family (run 0 of action-balanced is grpo3).
GIF3_RUNS = {
    "macro_gifmcts": ["grpo3_gifmcts", "macro_s1_gifmcts", "macro_s2_gifmcts"],
    "effect_gifmcts": ["effect_s0_gifmcts", "effect_s1_gifmcts", "effect_s2_gifmcts"],
}

CONFIRM6_SOURCES = [
    ("random",            "Random",            "confirm6_s01",    "random"),
    ("base4b",            "Base 4B",           "confirm6_search", "base4b"),
    ("base4b_worldcoder", "Base+WorldCoder",   "confirm6_search", "base4b_worldcoder"),
    ("base4b_gifmcts",    "Base+GIF-MCTS",     "confirm6_search", "base4b_gifmcts"),
    ("sft3",              "SFT",               "confirm6_s01",    "sft3"),
    ("sft3_gifmcts",      "SFT+GIF-MCTS",      "confirm6_search_ft", "sft3_gifmcts"),
    ("uniform_s0",        "GRPO unif. s0",     "confirm6_s01",    "uniform_s0"),
    ("uniform_s1",        "GRPO unif. s1",     "confirm6_s01",    "uniform_s1"),
    ("uniform_s2",        "GRPO unif. s2",     "confirm6_w3",     "uniform_s2"),
    ("macro_s0",          "GRPO macro s0",     "confirm6_s01",    "macro_s0"),
    ("macro_s1",          "GRPO macro s1",     "confirm6_s01",    "macro_s1"),
    ("macro_s2",          "GRPO macro s2",     "confirm6_w3",     "macro_s2"),
    ("macro_only_s0",     "GRPO mac.-only s0", "confirm6_w3",     "macro_only_s0"),
    ("effect_field_s0",   "GRPO eff.+fld s0",  "confirm6_w3",     "effect_field_s0"),
    ("grpo3_gifmcts",     "GRPO mac.+MCTS",    "confirm6_search_ft", "grpo3_gifmcts"),
    ("effect_s0",         "GRPO eff. s0",      "confirm6_s01",    "effect_s0"),
    ("effect_s1",         "GRPO eff. s1",      "confirm6_s01",    "effect_s1"),
    ("effect_s2",         "GRPO eff. s2",      "confirm6_w3",     "effect_s2"),
    ("sft3_prec_opt",     "SFT (prec-opt)",    "decoupled_effect_confirm6_effect_prec_opt", "sft3"),
    ("decoupled_s0",      "CodeWM-RL s0",      "decoupled_effect_confirm6_effect_prec_opt", "decoupled_effect_s0"),
    ("decoupled_s1",      "CodeWM-RL s1",      "decoupled_effect_confirm6_effect_prec_opt", "decoupled_effect_s1"),
    ("decoupled_s2",      "CodeWM-RL s2",      "decoupled_effect_confirm6_effect_prec_opt", "decoupled_effect_s2"),
    ("effect_s0_gifmcts", "GRPO eff.+MCTS",    "confirm6_search_ft", "effect_s0_gifmcts"),
    ("teacher",           "Teacher 671B",      "confirm6_teacher", "teacher"),
]

SHORT = {
    "minigrid:MiniGrid-DoorKey-6x6-v0": "DoorKey-6x6",
    "minigrid:MiniGrid-Empty-Random-6x6-v0": "Empty-Random-6x6",
    "minigrid:MiniGrid-LavaGapS5-v0": "LavaGapS5",
    "minigrid:MiniGrid-MultiRoom-N2-S4-v0": "MultiRoom-N2-S4",
    "minigrid:MiniGrid-GoToObject-8x8-N2-v0": "GoToObject-8x8-N2",
    "minigrid:MiniGrid-ObstructedMaze-1Dlh-v0": "ObstructedMaze-1Dlh",
    "minigrid:BabyAI-GoToObjDoor-v0": "GoToObjDoor",
    "minigrid:BabyAI-ActionObjDoor-v0": "ActionObjDoor",
    "minigrid:BabyAI-FindObjS5-v0": "FindObjS5",
    "game:catch": "catch",
    "game:freeway": "freeway",
    "game:snake": "snake",
    "game:flappy": "flappy",
    "cwmb:Acrobot-v1": "Acrobot",
    "minigrid:BabyAI-Pickup-v0": "Pickup",
    "minigrid:BabyAI-PutNextLocalS5N3-v0": "PutNextLocalS5N3",
    "minigrid:BabyAI-OpenDoor-v0": "OpenDoor",
    "minigrid:BabyAI-Unlock-v0": "Unlock",
    "minigrid:BabyAI-UnblockPickup-v0": "UnblockPickup",
    "minigrid:BabyAI-KeyCorridorS3R2-v0": "KeyCorridorS3R2",
}


def group(spec: str) -> str:
    if spec.startswith("minigrid:"):
        return "minigrid"
    if spec.startswith(("game:", "lite:")):
        return "arcade"
    return "other"


def load_sources(sources: list[tuple[str, str, str, str]]) -> tuple[list[str], dict[str, np.ndarray]]:
    cache: dict[str, dict] = {}
    specs: list[str] | None = None
    mats: dict[str, np.ndarray] = {}
    for key, _, cdir, skey in sources:
        if cdir not in cache:
            if (CTRL / cdir / "results.json").exists():
                cache[cdir] = json.loads((CTRL / cdir / "results.json").read_text())
            else:  # revised-planner runs store one results.json per environment
                envs: dict = {}
                for f in sorted((CTRL / cdir).glob("*/results.json")):
                    envs.update(json.loads(f.read_text())["envs"])
                cache[cdir] = {"envs": envs}
        data = cache[cdir]
        if specs is None:
            specs = [s for s in data["envs"] if not is_excluded(s)]
        rows = []
        for s in specs:
            e = data["envs"][s]
            if skey in e["policies"]:
                rows.append([float(_episode_success(s, ep, int(e["max_steps"]))) for ep in e["policies"][skey]["episodes"]])
            else:
                rows.append([0.0] * 10)
        mats[key] = np.array(rows, dtype=float)
    assert specs is not None
    return specs, mats


def concat_sources(*parts: tuple[list[str], dict[str, np.ndarray]]) -> tuple[list[str], dict[str, np.ndarray]]:
    specs = [s for sp, _ in parts for s in sp]
    keys = set.intersection(*(set(m) for _, m in parts))
    return specs, {k: np.concatenate([m[k] for _, m in parts], axis=0) for k in keys}


def boot_indices(n_env: int, n_ep: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    ei = rng.integers(0, n_env, size=(B, n_env))
    si = rng.integers(0, n_ep, size=(B, n_env, n_ep))
    return ei, si


def boot_mean(m: np.ndarray, ei: np.ndarray, si: np.ndarray) -> np.ndarray:
    rows = m[ei]  # B x n_env x n_ep
    return np.take_along_axis(rows, si, axis=2).mean(axis=(1, 2))


def summarize(specs: list[str], mats: dict[str, np.ndarray], pairs: list[tuple[str, str]], seed: int) -> dict:
    pooled = dict(mats)
    for fam in ("uniform", "macro", "effect", "decoupled"):
        ks = [f"{fam}_s{i}" for i in (0, 1, 2) if f"{fam}_s{i}" in mats]
        if ks:
            pooled[f"{fam}_mean"] = sum(mats[k] for k in ks) / len(ks)
    for fam, ks in GIF3_RUNS.items():
        if all(k in mats for k in ks):
            pooled[f"{fam}_mean"] = sum(mats[k] for k in ks) / len(ks)
    out: dict = {"envs": {s: {p: float(m[i].mean()) for p, m in pooled.items()} for i, s in enumerate(specs)}}
    for g in ("all", "minigrid", "arcade"):
        idx = [i for i, s in enumerate(specs) if g == "all" or group(s) == g]
        if not idx:
            continue
        rng = np.random.default_rng(seed)
        n_ep = next(iter(mats.values())).shape[1]
        ei, si = boot_indices(len(idx), n_ep, rng)
        res = {"n_env": len(idx)}
        boots = {}
        for p, m in pooled.items():
            sub = m[idx]
            boots[p] = boot_mean(sub, ei, si)
            lo, hi = np.percentile(boots[p], [2.5, 97.5])
            res[p] = {"mean": round(float(sub.mean()), 4), "ci": [round(float(lo), 4), round(float(hi), 4)]}
        for a, b in pairs:
            if a not in boots or b not in boots:
                continue
            diff = boots[a] - boots[b]
            lo, hi = np.percentile(diff, [2.5, 97.5])
            res[f"{a}-{b}"] = {
                "mean": round(float(pooled[a][idx].mean() - pooled[b][idx].mean()), 4),
                "ci": [round(float(lo), 4), round(float(hi), 4)],
            }
        out[g] = res
    return out


def figure(specs: list[str], mats: dict[str, np.ndarray], stats: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Nimbus Roman", "Times New Roman", "STIXGeneral"],
        "mathtext.fontset": "stix",
        "font.size": 9.5,
        "axes.linewidth": 0.65,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "pdf.fonttype": 42,
    })

    pooled = dict(mats)
    pooled["effect_mean"] = (mats["effect_s0"] + mats["effect_s1"] + mats["effect_s2"]) / 3.0
    pooled["decoupled_mean"] = (mats["decoupled_s0"] + mats["decoupled_s1"] + mats["decoupled_s2"]) / 3.0
    eff_mcts = ("effect_gifmcts_mean", "Eff.-GRPO + GIF-MCTS")
    if eff_mcts[0] in stats["all"]:
        pooled[eff_mcts[0]] = sum(mats[k] for k in GIF3_RUNS["effect_gifmcts"]) / 3.0
    else:
        eff_mcts = ("effect_s0_gifmcts", "Eff.-GRPO + GIF-MCTS")
    pols = [
        ("base4b",            "Base 4B",               "#d9e2ec"),
        ("base4b_gifmcts",    "Base + GIF-MCTS",       "#9aa3b2"),
        ("sft3",              "SFT",                   "#c9daf8"),
        ("sft3_gifmcts",      "SFT + GIF-MCTS",        "#677ca5"),
        ("decoupled_mean",    "CodeWM-RL",             "#bc5090"),
        (eff_mcts[0],         "Eff.-GRPO + GIF-MCTS",  "#003f5c"),
        ("teacher",           "Teacher (671B)",        "#ffa600"),
    ]

    fig = plt.figure(figsize=(6.8, 3.02))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.02, 1.48], wspace=0.44)

    ax = fig.add_subplot(gs[0])
    groups = [("all", f"All\n({stats['all']['n_env']})"),
              ("minigrid", f"Grid\n({stats['minigrid']['n_env']})"),
              ("arcade", f"Arcade\n({stats['arcade']['n_env']})")]
    w = 0.115
    n_p = len(pols)
    ax.yaxis.grid(True, linestyle=":", linewidth=0.5, color="#cbd5e1", zorder=0)
    ax.set_axisbelow(True)
    for j, (p, lbl, col) in enumerate(pols):
        xs, ys = [], []
        for i, (g, _) in enumerate(groups):
            s = stats[g][p]
            xs.append(i + (j - (n_p - 1) / 2) * w)
            ys.append(100 * s["mean"])
        ax.bar(xs, ys, w, color=col, label=lbl, edgecolor="#1e2637", linewidth=0.35, zorder=3)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[1] for g in groups], fontsize=8.4, linespacing=1.0)
    ax.set_ylabel("Success rate (%)", fontsize=9.2)
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.tick_params(axis="y", labelsize=8.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("(a) Success by domain", fontsize=9.6, pad=6)

    ax2 = fig.add_subplot(gs[1])
    order = sorted(
        range(len(specs)),
        key=lambda i: (group(specs[i]) != "minigrid", group(specs[i]) != "arcade", specs[i]),
    )
    grid = np.array([[pooled[p][i].mean() * 100 for p, _, _ in pols] for i in order])
    navy_cmap = LinearSegmentedColormap.from_list(
        "ref_navy", ["#ffffff", "#f1f5f9", "#c9daf8", "#677ca5", "#003f5c"]
    )
    ax2.imshow(grid, cmap=navy_cmap, vmin=0, vmax=105, aspect="auto")
    # Crisp thin cell borders
    ax2.set_xticks(np.arange(-0.5, grid.shape[1], 1), minor=True)
    ax2.set_yticks(np.arange(-0.5, grid.shape[0], 1), minor=True)
    ax2.grid(which="minor", color="#e2e8f0", linestyle="-", linewidth=0.45)
    ax2.tick_params(which="minor", length=0)

    for r in range(grid.shape[0]):
        for c in range(grid.shape[1]):
            v = grid[r, c]
            ax2.text(c, r, f"{v:.0f}", ha="center", va="center", fontsize=7.0,
                     fontweight="bold" if v >= 80 else "normal",
                     color="white" if v >= 72 else "#1e2637")
    short_labels = ["Base", "Base+MCTS", "SFT", "SFT+MCTS", "CodeWM-RL", "Eff.+MCTS", "Teacher"]
    ax2.set_xticks(range(len(pols)))
    ax2.set_xticklabels(short_labels, rotation=26, ha="right", rotation_mode="anchor", fontsize=7.8)
    ax2.set_yticks(range(len(order)))
    ax2.set_yticklabels([SHORT.get(specs[i], specs[i]) for i in order], fontsize=7.4)
    n_mg = sum(group(s) == "minigrid" for s in specs)
    n_ar = sum(group(s) == "arcade" for s in specs)
    for y in (n_mg - 0.5, n_mg + n_ar - 0.5):
        ax2.axhline(y, color="#003f5c", linewidth=0.85)
    for sp in ax2.spines.values():
        sp.set_edgecolor("#475569")
        sp.set_linewidth(0.6)
    ax2.tick_params(which="major", length=0)
    ax2.set_title("(b) Success per environment (%)", fontsize=9.6, pad=6)

    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.48, -0.07), ncol=4,
               frameon=False, fontsize=8.2, handlelength=1.15, columnspacing=1.1, labelspacing=0.35)

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.03)


def main() -> None:
    if os.environ.get("REVISED") == "1":
        t_specs, t_mats = concat_sources(load_sources(REV_TEST16_SOURCES), load_sources(REV_CONFIRM6_SOURCES))
        t_stats = summarize(t_specs, t_mats, [], seed=0)
        (ROOT / "scripts" / "paper" / "control_stats_revised.json").write_text(json.dumps({"test": t_stats}, indent=2) + "\n")
        figure(t_specs, t_mats, t_stats, PAPER_ASSETS / "fig_test16_control.pdf")
        print("Updated control_stats_revised.json and fig_test16_control.pdf (revised planner)")
        return
    t16 = load_sources(TEST16_SOURCES)
    c6 = load_sources(CONFIRM6_SOURCES)
    t_specs, t_mats = concat_sources(t16, c6)
    t_stats = summarize(
        t_specs,
        t_mats,
        [
            ("decoupled_mean", "uniform_mean"),
            ("decoupled_mean", "macro_mean"),
            ("decoupled_mean", "effect_mean"),
            ("decoupled_mean", "base4b"),
            ("decoupled_mean", "base4b_gifmcts"),
            ("decoupled_mean", "sft3"),
            ("decoupled_mean", "sft3_prec_opt"),
            ("effect_mean", "uniform_mean"),
            ("effect_mean", "macro_mean"),
            ("effect_mean", "base4b"),
            ("effect_mean", "base4b_gifmcts"),
            ("effect_mean", "sft3"),
            ("effect_s0_gifmcts", "sft3_gifmcts"),
            ("effect_s0_gifmcts", "base4b_gifmcts"),
            ("grpo3_gifmcts", "sft3_gifmcts"),
            ("sft3_gifmcts", "sft3"),
            ("sft3", "base4b"),
            ("teacher", "decoupled_mean"),
            ("teacher", "effect_mean"),
        ],
        seed=0,
    )
    d14 = load_sources(DEV14_SOURCES)
    d_specs, d_mats = d14
    d_stats = summarize(
        d_specs,
        d_mats,
        [
            ("decoupled_mean", "uniform_mean"),
            ("decoupled_mean", "macro_mean"),
            ("decoupled_mean", "effect_mean"),
            ("decoupled_mean", "sft3"),
            ("decoupled_mean", "sft3_prec_opt"),
            ("effect_mean", "uniform_mean"),
            ("effect_mean", "macro_mean"),
            ("effect_mean", "sft3"),
            ("macro_mean", "uniform_mean"),
            ("teacher", "decoupled_mean"),
            ("teacher", "effect_mean"),
        ],
        seed=1,
    )
    a_specs, a_mats = concat_sources(d14, t16, c6)
    a_stats = summarize(
        a_specs,
        a_mats,
        [
            ("decoupled_mean", "sft3"),
            ("decoupled_mean", "sft3_prec_opt"),
            ("decoupled_mean", "effect_mean"),
            ("decoupled_mean", "uniform_mean"),
        ],
        seed=2,
    )
    stats = {"test": t_stats, "dev14": d_stats, "all34": a_stats}
    (ROOT / "scripts" / "paper" / "control_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    figure(t_specs, t_mats, t_stats, PAPER_ASSETS / "fig_test16_control.pdf")
    print("Updated control_stats.json and fig_test16_control.pdf")


if __name__ == "__main__":
    main()
