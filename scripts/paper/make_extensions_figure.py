"""Generate the RQ5 scaling, cross-family transfer, and reasoning-mode RL bar chart.

Outputs $CODEWM_PAPER_ASSETS/fig_extensions.pdf (default: outputs/figures/fig_extensions.pdf,
and optional preview PNG via PREVIEW_PNG env).

Usage: python3 scripts/paper/make_extensions_figure.py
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
        "font.size": 8.5,
        "axes.linewidth": 0.65,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "pdf.fonttype": 42,
    })

    models = [
        "Qwen3.5\n4B",
        "Qwen3.5\n9B",
        "Llama-3.1\n8B",
        "Qwen3.5-9B\nreasoning",
    ]
    val_sft = [25.7, 37.1, 26.4, 57.1]
    val_rl = [52.4, 45.0, 29.3, 56.4]
    f9_sft = [47.8, 58.9, 37.8, 75.6]
    f9_rl = [55.9, 70.4, 41.1, 88.5]

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(3.20, 2.45), sharex=True,
        gridspec_kw={"hspace": 0.28},
    )

    x = np.arange(len(models))
    w = 0.35
    col_sft = "#d9e2ec"
    col_rl = "#003f5c"
    edge = "#1e2637"
    col_gpt = "#c76d00"
    col_top = "#7a5195"

    def draw_panel(ax, sft_vals, rl_vals, title, gpt_ref, top_ref, top_label, ylim, top_lbl_above=True):
        ax.yaxis.grid(True, linestyle=":", linewidth=0.5, color="#cbd5e1", zorder=0)
        ax.set_axisbelow(True)

        b1 = ax.bar(
            x - w / 2 - 0.015, sft_vals, w,
            color=col_sft, edgecolor=edge, linewidth=0.45, label="SFT", zorder=3,
        )
        b2 = ax.bar(
            x + w / 2 + 0.015, rl_vals, w,
            color=col_rl, edgecolor=edge, linewidth=0.45, label="CodeWM-RL", zorder=3,
        )

        # Frontier zero-shot reference lines
        ax.axhline(gpt_ref, color=col_gpt, linestyle="--", linewidth=0.95, zorder=2)
        ax.axhline(top_ref, color=col_top, linestyle=":", linewidth=1.0, zorder=2)

        ax.text(
            -0.49, gpt_ref + 1.0, f"gpt-oss-120b ({gpt_ref:.1f})",
            fontsize=6.6, color=col_gpt, ha="left", va="bottom",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.2, alpha=0.85),
            zorder=4,
        )
        ax.text(
            -0.49, top_ref + (1.4 if top_lbl_above else -1.8),
            f"{top_label} ({top_ref:.1f})",
            fontsize=6.6, color=col_top, ha="left",
            va="bottom" if top_lbl_above else "top",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.2, alpha=0.85),
            zorder=4,
        )

        # Exact value above every bar; +delta gain cleanly inside the navy CodeWM-RL bar
        for rect, val in zip(b1, sft_vals):
            ax.text(
                rect.get_x() + rect.get_width() / 2, val + 1.0, f"{val:.1f}",
                ha="center", va="bottom", fontsize=6.9, color="#334155",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.15, alpha=0.88) if val > 70 else None,
                zorder=5,
            )
        for rect, s_val, r_val in zip(b2, sft_vals, rl_vals):
            cx = rect.get_x() + rect.get_width() / 2
            # A label above a bar this tall would sit on the top reference line, so put it inside.
            inside = r_val + 10.0 > top_ref
            ax.text(
                cx, r_val - 1.2 if inside else r_val + 1.0, f"{r_val:.1f}",
                ha="center", va="top" if inside else "bottom", fontsize=7.0, fontweight="bold",
                color="white" if inside else col_rl,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.15, alpha=0.90)
                if (r_val > 65 and not inside) else None,
                zorder=6,
            )
            delta = r_val - s_val
            if delta > 0:
                ax.text(
                    cx, r_val - (12.0 if inside else 4.0), f"+{delta:.1f}",
                    ha="center", va="top", fontsize=6.3, fontweight="bold",
                    color="white", zorder=6,
                )

        ax.set_xlim(-0.56, len(models) - 0.44)
        ax.set_ylim(0, ylim)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.tick_params(axis="y", labelsize=7.8)
        ax.set_ylabel("Success (%)", fontsize=8.3)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(title, fontsize=8.8, pad=4, loc="left")

    draw_panel(
        ax1, val_sft, val_rl,
        "(a) Validation (14 tasks)",
        gpt_ref=75.0, top_ref=88.6, top_label="Opus 5.5",
        ylim=107,
    )
    draw_panel(
        ax2, f9_sft, f9_rl,
        "(b) Extra-Test (9 tasks)",
        gpt_ref=85.6, top_ref=97.8, top_label="Opus 5.5 / Gemini 3.1 Pro",
        ylim=113,
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(models, fontsize=7.8, linespacing=0.95)
    ax1.tick_params(axis="x", length=0)

    handles, labels = ax1.get_legend_handles_labels()
    ax1.legend(
        handles, labels,
        loc="lower right", bbox_to_anchor=(1.01, 0.99),
        ncol=2, frameon=False, fontsize=7.7,
        handlelength=1.1, columnspacing=0.85, handletextpad=0.35,
    )

    ASSETS.mkdir(parents=True, exist_ok=True)
    out = ASSETS / "fig_extensions.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    print(f"Wrote {out}")

    preview = os.environ.get("PREVIEW_PNG")
    if preview:
        fig.savefig(preview, dpi=300, bbox_inches="tight", pad_inches=0.04)
        print(f"Wrote {preview}")


if __name__ == "__main__":
    main()
