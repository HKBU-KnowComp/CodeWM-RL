#!/usr/bin/env python3
"""Generate the phase-asymmetry and 9B reasoning-priors figure (Appendix C).

Outputs $CODEWM_PAPER_ASSETS/fig_asymmetry.pdf (default: outputs/figures/fig_asymmetry.pdf).

Usage: python3 scripts/paper/make_asymmetry_figure.py
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ASSETS = Path(os.environ.get("CODEWM_PAPER_ASSETS", str(ROOT / "outputs" / "figures")))


def main() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Nimbus Roman", "Times New Roman", "STIXGeneral"],
        "mathtext.fontset": "stix",
        "font.size": 9.2,
        "axes.linewidth": 0.65,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "pdf.fonttype": 42,
    })

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.8, 2.38),
        gridspec_kw={"width_ratios": [1.06, 1.12], "wspace": 0.22},
    )

    # ---- Panel (a): RL helps the state program only ----
    # Pairs: (4B state, 4B outcome, 9B state, 9B outcome)
    centers = np.array([0.0, 1.0, 2.35, 3.35])
    before = [25.7, 52.4, 37.1, 50.5]
    after = [52.4, 44.0, 45.0, 42.6]
    is_state = [True, False, True, False]
    deltas = [a - b for b, a in zip(before, after)]

    w = 0.34
    col_before = "#d9e2ec"
    col_state = "#003f5c"
    col_outcome = "#ffa600"

    ax1.yaxis.grid(True, linestyle=":", linewidth=0.5, color="#cbd5e1", zorder=0)
    ax1.set_axisbelow(True)

    # Plot bars with clean legend entries
    b_before = ax1.bar(
        centers - w / 2 - 0.015, before, w,
        color=col_before, edgecolor="#1e2637", linewidth=0.45,
        label="Before RL", zorder=3,
    )
    state_idx = [i for i, f in enumerate(is_state) if f]
    out_idx = [i for i, f in enumerate(is_state) if not f]
    b_state = ax1.bar(
        centers[state_idx] + w / 2 + 0.015, [after[i] for i in state_idx], w,
        color=col_state, edgecolor="#1e2637", linewidth=0.45,
        label="After RL (state)", zorder=3,
    )
    b_out = ax1.bar(
        centers[out_idx] + w / 2 + 0.015, [after[i] for i in out_idx], w,
        color=col_outcome, edgecolor="#1e2637", linewidth=0.45,
        label="After RL (outcome)", zorder=3,
    )

    # Bar value labels
    for rect, val in zip(b_before, before):
        ax1.text(
            rect.get_x() + rect.get_width() / 2, val + 1.3, f"{val:.1f}",
            ha="center", va="bottom", fontsize=7.4, color="#334155", zorder=5,
        )
    for rect, val in zip(list(b_state) + list(b_out), [after[i] for i in state_idx] + [after[i] for i in out_idx]):
        ax1.text(
            rect.get_x() + rect.get_width() / 2, val + 1.3, f"{val:.1f}",
            ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#1e2637", zorder=5,
        )

    # Delta annotations neatly above each pair (clean typographic labels, no infographic boxes)
    for c, b_val, a_val, d in zip(centers, before, after, deltas):
        y_top = max(b_val, a_val) + 8.0
        d_col = "#1f6f43" if d > 0 else "#a63a3a"
        ax1.text(
            c, y_top, f"{d:+.1f}",
            ha="center", va="bottom", fontsize=8.0, fontweight="bold",
            color=d_col,
            zorder=6,
        )

    # Subtle divider between 4B and 9B
    ax1.axvline(1.675, color="#cbd5e1", linestyle="--", linewidth=0.7, zorder=1)

    ax1.set_xticks(centers)
    ax1.set_xticklabels(["RL on\nstate", "RL on\noutcome", "RL on\nstate", "RL on\noutcome"], fontsize=7.9, linespacing=1.0)
    ax1.set_xlim(-0.58, 3.93)
    ax1.set_ylim(0, 76)
    ax1.set_yticks([0, 20, 40, 60])
    ax1.tick_params(axis="y", labelsize=8.3)
    ax1.set_ylabel("Validation success (%)", fontsize=9.0)
    ax1.spines[["top", "right"]].set_visible(False)

    # Backbone group captions underneath x-ticks
    ax1.text(0.5, -0.23, "Qwen3.5-4B", transform=ax1.get_xaxis_transform(),
             ha="center", va="top", fontsize=8.4, fontweight="bold", color="#1e2637")
    ax1.text(2.85, -0.23, "Qwen3.5-9B", transform=ax1.get_xaxis_transform(),
             ha="center", va="top", fontsize=8.4, fontweight="bold", color="#1e2637")

    ax1.set_title("(a) RL helps the state program only", fontsize=9.5, pad=26)
    ax1.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3,
        frameon=False, fontsize=7.5, handlelength=1.05, columnspacing=0.85, handletextpad=0.35,
    )

    # ---- Panel (b): Reasoning supplies reward priors (9B) ----
    labels_b = [
        "SFT",
        "Reas.\nonly",
        "CodeWM-\nRL",
        "+ Reas.\n(1× calls)",
        "+ Reas.\n(2× calls)",
    ]
    vals_b = [37.1, 25.7, 45.0, 46.9, 57.6]
    cols_b = ["#d9e2ec", "#cbd5e1", "#8fb3d4", "#487aa1", "#003f5c"]
    xb = np.arange(len(labels_b))
    wb = 0.62

    ax2.yaxis.grid(True, linestyle=":", linewidth=0.5, color="#cbd5e1", zorder=0)
    ax2.set_axisbelow(True)

    bars_b = ax2.bar(xb, vals_b, wb, color=cols_b, edgecolor="#1e2637", linewidth=0.45, zorder=3)
    for rect, val, i in zip(bars_b, vals_b, range(len(vals_b))):
        ax2.text(
            rect.get_x() + rect.get_width() / 2, val + 1.4, f"{val:.1f}",
            ha="center", va="bottom", fontsize=7.8,
            fontweight="bold" if i == len(vals_b) - 1 else "normal",
            color="#003f5c" if i == len(vals_b) - 1 else "#1e2637",
            zorder=5,
        )

    ax2.set_xticks(xb)
    ax2.set_xticklabels(labels_b, fontsize=7.6, linespacing=1.05)
    ax2.set_xlim(-0.55, len(labels_b) - 0.45)
    ax2.set_ylim(0, 76)
    ax2.set_yticks([0, 20, 40, 60])
    ax2.tick_params(axis="y", labelsize=8.3)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.set_title("(b) Reasoning supplies reward priors (Qwen3.5-9B)", fontsize=9.5, pad=26)

    ASSETS.mkdir(parents=True, exist_ok=True)
    out = ASSETS / "fig_asymmetry.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.03)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
