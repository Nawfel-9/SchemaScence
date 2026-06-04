"""Render a simple pipeline overview figure (Figure 1) as a PNG for the paper.

Pure matplotlib (no TikZ), so the LaTeX project compiles without extra packages.

    conda run -n SS python experiments/make_pipeline_figure.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "tex" / "figures" / "fig_pipeline.png"


def box(ax, x, y, w, h, text, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                linewidth=1.2, edgecolor="#111827", facecolor=fc))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5, wrap=True)


def arrow(ax, x1, y1, x2, y2, style="-|>", color="#374151", ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=12,
                                 lw=1.3, color=color, linestyle=ls,
                                 shrinkA=2, shrinkB=2))


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 3.4))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 3.4)
    ax.axis("off")

    y = 1.9
    h = 0.8
    w = 1.45
    gap = 0.25
    xs = []
    x = 0.15
    stages = [
        ("Diagram +\nQuestion", "#e5e7eb"),
        ("Cartographer\n(tiling)", "#dbeafe"),
        ("Spotter\n(detections)", "#dbeafe"),
        ("Connector\n(typed graph)", "#dbeafe"),
        ("Reasoner\n(graph-first)", "#dbeafe"),
        ("Fusion\npolicy", "#dcfce7"),
        ("Answer +\nevidence trail", "#e5e7eb"),
    ]
    for text, fc in stages:
        box(ax, x, y, w, h, text, fc)
        xs.append((x, x + w))
        x += w + gap

    for i in range(len(stages) - 1):
        arrow(ax, xs[i][1], y + h / 2, xs[i + 1][0], y + h / 2)

    # Visual verifier branch (full image -> fusion), drawn below.
    vy = 0.55
    vx = xs[2][0]
    vw = xs[4][1] - xs[2][0]
    box(ax, vx, vy, vw, 0.7, "Visual verifier  (full-image VLM pass = single-shot baseline)", "#fee2e2")
    # image feeds verifier
    arrow(ax, xs[0][1], y, vx + vw * 0.15, vy + 0.7, style="-|>", color="#b91c1c", ls=(0, (4, 3)))
    # verifier feeds fusion
    arrow(ax, vx + vw, vy + 0.35, xs[5][0] + 0.2, y, style="-|>", color="#b91c1c", ls=(0, (4, 3)))

    ax.text(xs[1][0], y + h + 0.28, "graph pipeline (cached by image MD5; emits inspectable artifacts)",
            fontsize=8, color="#1d4ed8")
    ax.text(vx, vy - 0.28, "always runs in the hybrid; provides the final answer on this benchmark",
            fontsize=8, color="#b91c1c")

    fig.tight_layout()
    fig.savefig(OUT, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
