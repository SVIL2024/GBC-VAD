"""Generate the GBC-VAD main framework figure.

The figure is drawn with matplotlib only. It mirrors the released code:
frozen CLIP snippets -> windowed temporal Transformer -> dual GCN branches
(similarity gc1/gc2, distance gc3/gc4) -> weighted concatenation -> two heads.
Only DBS and MSDG are highlighted as inference-time interventions.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

SKILL_SCRIPTS = Path(
    "C:/Users/Administrator/.workbuddy-ai/skills/nature-figure/scripts"
)
sys.path.insert(0, str(SKILL_SCRIPTS))

from audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402

# Mandatory editable-text settings.
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Liberation Sans"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 7,
    "axes.linewidth": 0.8,
})

HERE = Path(__file__).resolve().parent
OUT = HERE / "gbc_main_figure"

PALETTE = {
    "neutral": "#E8E8E8",
    "neutral_edge": "#7A7A7A",
    "sim": "#F7DEDA",
    "sim_edge": "#B64342",
    "dist": "#DCE8F5",
    "dist_edge": "#0F4D92",
    "calib": "#FFF1C9",
    "calib_edge": "#A8791B",
    "text": "#272727",
    "muted": "#606060",
}


def add_box(ax, xy, w, h, text, fc, ec, fontsize=7.0, fontweight="normal",
            linestyle="-", linewidth=0.9, text_color=None):
    x, y = xy
    patch = FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.035,rounding_size=0.09",
        facecolor=fc, edgecolor=ec, linestyle=linestyle, linewidth=linewidth,
        zorder=2,
    )
    ax.add_patch(patch)
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize,
            fontweight=fontweight, color=text_color or PALETTE["text"],
            zorder=3, linespacing=1.25)
    return patch


def add_arrow(ax, start, end, color=None, style="-", rad=0.0, lw=1.1,
              arrowstyle="-|>"):
    patch = FancyArrowPatch(
        start, end, arrowstyle=arrowstyle, mutation_scale=8,
        linewidth=lw, linestyle=style,
        color=color or PALETTE["muted"],
        connectionstyle=f"arc3,rad={rad}", zorder=1,
        shrinkA=2, shrinkB=2,
    )
    ax.add_patch(patch)
    return patch


def add_panel_label(ax, label):
    from matplotlib.transforms import ScaledTranslation
    offset = ScaledTranslation(2 / 72, 3 / 72, ax.figure.dpi_scale_trans)
    ax.text(0, 1, label, transform=ax.transAxes + offset,
            fontsize=8, fontweight="bold", color=PALETTE["text"],
            ha="left", va="bottom", zorder=10)


def draw_pipeline(ax):
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    add_box(ax, (1.15, 8.55), 2.1, 1.5,
            "Frozen CLIP snippets\nX: 256 × 512\n16 frames / snippet",
            PALETTE["neutral"], PALETTE["neutral_edge"], fontsize=6.8)

    add_box(ax, (4.05, 8.55), 3.5, 1.5,
            "Windowed temporal Transformer\nW = 8 (UCF) / 64 (XD)\nweights frozen",
            PALETTE["neutral"], PALETTE["neutral_edge"], fontsize=6.5)

    add_box(ax, (7.55, 8.55), 1.8, 1.2,
            "Transformed\nfeatures Z",
            PALETTE["neutral"], PALETTE["neutral_edge"], fontsize=7.0)

    add_arrow(ax, (2.20, 8.55), (2.30, 8.55))
    add_arrow(ax, (5.80, 8.55), (6.65, 8.55))

    add_box(ax, (2.45, 5.65), 3.9, 1.45,
            "Content-similarity graph\nAₛ = row-softmax(thr(cos, 0.7))",
            PALETTE["sim"], PALETTE["sim_edge"], fontsize=7.0)

    add_box(ax, (7.05, 5.65), 4.2, 1.45,
            "Temporal-distance graph\nAᵈ / A_MSDG",
            PALETTE["dist"], PALETTE["dist_edge"], fontsize=7.0)

    add_arrow(ax, (7.05, 7.95), (3.1, 6.38), rad=0.10)
    add_arrow(ax, (7.55, 7.95), (7.05, 6.38))

    add_box(ax, (2.45, 3.55), 3.0, 1.1,
            "GCN₁ → GCN₂\nx₁", PALETTE["sim"], PALETTE["sim_edge"], fontsize=7.0)
    add_box(ax, (7.05, 3.55), 3.2, 1.1,
            "GCN₃ → GCN₄\nx₂", PALETTE["dist"], PALETTE["dist_edge"], fontsize=7.0)

    add_arrow(ax, (2.45, 4.92), (2.45, 4.10))
    add_arrow(ax, (7.05, 4.92), (7.05, 4.10))

    add_box(ax, (2.45, 2.05), 2.6, 0.9,
            "DBS: w₁ = 0\nremove x₁ path",
            PALETTE["calib"], PALETTE["calib_edge"], fontsize=7.0,
            fontweight="bold")
    add_box(ax, (6.90, 2.05), 4.4, 0.95,
            "MSDG: τ₁ = 2, τ₂ = e, α = 0.5\nw₂ = 1.5 (retain prior)",
            PALETTE["calib"], PALETTE["calib_edge"], fontsize=6.6,
            fontweight="bold")

    add_arrow(ax, (2.45, 3.00), (2.45, 2.50))
    add_arrow(ax, (7.05, 3.00), (6.90, 2.52))

    add_box(ax, (4.45, 0.70), 4.2, 0.95,
            "Concat → frozen linear → two heads\n(frozen text prompts)",
            PALETTE["neutral"], PALETTE["neutral_edge"], fontsize=6.4)
    add_box(ax, (8.65, 0.70), 2.2, 0.95,
            "p₁ coarse / p₂ fine\nUCF AUC1 / XD AP2",
            PALETTE["neutral"], PALETTE["neutral_edge"], fontsize=6.8)

    add_arrow(ax, (2.45, 1.60), (3.05, 1.15), color=PALETTE["sim_edge"], rad=-0.08)
    add_arrow(ax, (6.90, 1.58), (6.10, 1.18), color=PALETTE["dist_edge"], rad=0.08)
    add_arrow(ax, (6.55, 0.70), (7.55, 0.70))

    add_panel_label(ax, "a")


def draw_calibration(ax):
    ax.set_xlim(0, 4)
    ax.set_ylim(0, 10)
    ax.axis("off")

    ax.text(2.0, 9.55, "Calibration details", ha="center", va="center",
            fontsize=8, fontweight="bold", color=PALETTE["text"])

    add_box(ax, (2.0, 7.95), 3.6, 2.15,
            "DBS\n"
            "w₁ = 0, w₂ = 1.5\n"
            "h = Linear([0, 1.5 x₂])",
            PALETTE["calib"], PALETTE["calib_edge"], fontsize=7.0)

    add_box(ax, (2.0, 5.25), 3.6, 2.45,
            "MSDG\n"
            "A(i,j) = α·e^(−|i−j|/τ₁)\n"
            "         + (1−α)·e^(−|i−j|/τ₂)\n"
            "τ₁=2, τ₂=e, α=0.5",
            PALETTE["dist"], PALETTE["dist_edge"], fontsize=6.8)

    add_box(ax, (2.0, 2.85), 3.6, 1.75,
            "Exact identities\n"
            "α=1, τ₁=τ₂=e → official Aᵈ\n"
            "w₁=w₂=1 → official fusion",
            PALETTE["neutral"], PALETTE["neutral_edge"], fontsize=6.6)

    add_box(ax, (2.0, 0.75), 3.6, 1.35,
            "Rejected controls\n"
            "full attention · WPO · CGW\nhigher-order · row-norm · top-k",
            PALETTE["neutral"], PALETTE["neutral_edge"], fontsize=6.2,
            linestyle="--")

    add_panel_label(ax, "b")


def main():
    fig = plt.figure(figsize=(7.2, 3.6), facecolor="white")
    gs = fig.add_gridspec(1, 2, width_ratios=[3.2, 1.6],
                          left=0.012, right=0.988, top=0.90, bottom=0.045,
                          wspace=0.045)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    draw_pipeline(ax_a)
    draw_calibration(ax_b)

    fig.canvas.draw()

    require_matplotlib_panel_alignment(
        fig,
        json_out=str(OUT) + ".alignment.json",
        overlay_svg=str(OUT) + ".alignment.svg",
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        require_panel_labels=True,
        strict=True,
    )

    fig.savefig(str(OUT) + ".svg", bbox_inches="tight", facecolor="white")
    fig.savefig(str(OUT) + ".pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(str(OUT) + ".tiff", dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(str(OUT) + ".png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {OUT}.svg/.pdf/.tiff/.png")


if __name__ == "__main__":
    main()
