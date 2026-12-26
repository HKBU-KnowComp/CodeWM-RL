"""Generate the mechanistic no-op collapse + controlled 3-seed reward ablation figure.

Reads scripts/paper/grpo_advantage_analysis.json and the per-action accuracy of the two parts of
the test set (per_action_accuracy_test16.json and per_action_accuracy_confirm6.json), pooled over
transitions.

Outputs $CODEWM_PAPER_ASSETS/fig_noop_collapse.pdf (default: outputs/figures/fig_noop_collapse.pdf).

Usage: python3 scripts/paper/make_ablation_figure.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts" / "paper"
ASSETS = Path(os.environ.get("CODEWM_PAPER_ASSETS", str(ROOT / "outputs" / "figures")))


def pooled_per_action() -> dict:
    a = json.loads((SCRIPTS / "per_action_accuracy_test16.json").read_text())
    b = json.loads((SCRIPTS / "per_action_accuracy_test5.json").read_text())
    out = {}
    for run, ra in a.items():
        rb = b[run.replace("_test16", "_confirm6")]
        out[run] = {}
        for g in ra:
            if not isinstance(ra[g], dict):
                continue
            n = ra[g]["n"] + rb.get(g, {}).get("n", 0)
            k = ra[g]["acc"] * ra[g]["n"] + rb.get(g, {}).get("acc", 0.0) * rb.get(g, {}).get("n", 0)
            out[run][g] = {"acc": k / n, "n": n}
    return out


def main() -> None:
    adv = json.loads((SCRIPTS / "grpo_advantage_analysis.json").read_text())["sft3_test"]
    pa = pooled_per_action()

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

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.45, 1.92),
        gridspec_kw={"width_ratios": [0.95, 1.22], "wspace": 0.27},
    )

    # Panel (a): mean GRPO advantage of shortcut vs. interactive candidates for the three rewards
    modes = ["uniform", "macro", "effect"]
    mode_labels = [
        "Uniform",
        "Action-\nbalanced",
        "Effect-\nstratified",
    ]
    x = np.arange(len(modes))
    w = 0.34
    sc_vals = [adv[m]["shortcut_mean_adv"] for m in modes]
    in_vals = [adv[m]["interactive_mean_adv"] for m in modes]
    n_sc = adv["uniform"]["n_shortcuts"]
    n_in = adv["uniform"]["n_interactives"]

    ax1.yaxis.grid(True, linestyle=":", linewidth=0.5, color="#cbd5e1", zorder=0)
    ax1.set_axisbelow(True)

    b1 = ax1.bar(
        x - w / 2 - 0.015, sc_vals, w,
        color="#ffa600", edgecolor="#1e2637", linewidth=0.45,
        label=f"No-op shortcut ($n$={n_sc})", zorder=3,
    )
    b2 = ax1.bar(
        x + w / 2 + 0.015, in_vals, w,
        color="#003f5c", edgecolor="#1e2637", linewidth=0.45,
        label=f"Interactive ($n$={n_in})", zorder=3,
    )
    ax1.axhline(0.0, color="#1e2637", linewidth=0.65, zorder=4)

    for rect, val in zip(b1, sc_vals):
        off = 0.025 if val >= 0 else -0.025
        ax1.text(
            rect.get_x() + rect.get_width() / 2, val + off, f"{val:+.2f}",
            ha="center", va="bottom" if val >= 0 else "top",
            fontsize=7.8, fontweight="bold" if val < 0 else "normal",
            color="#1e2637", zorder=5,
        )
    for rect, val in zip(b2, in_vals):
        off = 0.025 if val >= 0 else -0.025
        ax1.text(
            rect.get_x() + rect.get_width() / 2, val + off, f"{val:+.2f}",
            ha="center", va="bottom" if val >= 0 else "top",
            fontsize=7.8, fontweight="bold" if val > 0.15 else "normal",
            color="#003f5c" if val > 0.15 else "#1e2637", zorder=5,
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(mode_labels, fontsize=8.4, linespacing=0.95)
    ax1.set_xlabel("Replay reward", fontsize=8.8, labelpad=3)
    ax1.set_xlim(-0.58, len(modes) - 0.42)
    ax1.set_ylabel("Mean GRPO advantage", fontsize=9.2)
    ax1.set_ylim(-0.34, 0.72)
    ax1.set_yticks([-0.25, 0.0, 0.25, 0.50])
    ax1.tick_params(axis="y", labelsize=8.3)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.set_title("(a) Advantage of SFT candidates", fontsize=9.6, pad=5)
    ax1.legend(
        fontsize=7.8, frameon=False, loc="upper right",
        handlelength=1.2, labelspacing=0.2, borderaxespad=0.2,
    )

    # Panel (b): per-action held-out accuracy matching the four rows of Table 2
    actions = [("nav", "Navigation"), ("pickup", "Pickup"), ("drop", "Drop"), ("toggle", "Toggle")]
    groups = [
        ("SFT",               ["pysft3_test16"],                                                           "#d9e2ec"),
        ("Uniform",           ["abl_uniform_s0_test16", "abl_uniform_s1_test16", "abl_uniform_s2_test16"], "#bdbdbd"),
        ("Action-balanced",   ["pygrpo3_test16", "abl_macro_s1_test16", "abl_macro_s2_test16"],            "#8faadc"),
        ("Effect-stratified", ["abl_effect_s0_test16", "abl_effect_s1_test16", "abl_effect_s2_test16"],    "#003f5c"),
    ]
    xa = np.arange(len(actions))
    wb = 0.19

    ax2.yaxis.grid(True, linestyle=":", linewidth=0.5, color="#cbd5e1", zorder=0)
    ax2.set_axisbelow(True)

    for j, (label, runs, col) in enumerate(groups):
        means = [float(np.mean([100.0 * pa[r][akey]["acc"] for r in runs])) for akey, _ in actions]
        xs = xa + (j - (len(groups) - 1) / 2.0) * wb
        ax2.bar(xs, means, wb, color=col, edgecolor="#1e2637", linewidth=0.45, label=label, zorder=3)

    ax2.set_xticks(xa)
    ax2.set_xticklabels([lbl for _, lbl in actions], fontsize=8.8)
    ax2.set_ylabel("Held-out accuracy (%)", fontsize=9.2)
    ax2.set_ylim(0, 105)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.tick_params(axis="y", labelsize=8.3)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.set_title("(b) Per-action accuracy on Test", fontsize=9.6, pad=5)
    ax2.legend(
        fontsize=7.9, frameon=False, loc="upper center", bbox_to_anchor=(0.48, -0.17),
        ncol=4, handlelength=1.0, columnspacing=0.8, handletextpad=0.35,
    )

    ASSETS.mkdir(parents=True, exist_ok=True)
    out = ASSETS / "fig_noop_collapse.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    print(f"Wrote {out}")

    preview = os.environ.get("PREVIEW_PNG")
    if preview:
        fig.savefig(preview, dpi=280, bbox_inches="tight", pad_inches=0.04)
        print(f"Wrote {preview}")


if __name__ == "__main__":
    main()
