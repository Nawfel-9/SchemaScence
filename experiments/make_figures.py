"""Generate paper figures from real experiment data only.

Reads:
  experiments/results/ablations.json   (run_ablations.py)
  paper/tables/dataset_stats.json       (dataset_stats.py)

Writes PNGs to paper/figures/. Every figure is derived from on-disk data; no
numbers are hard-coded. Run after the experiment completes:

    conda run -n SS python experiments/make_figures.py
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
ABL = ROOT / "experiments" / "results" / "ablations.json"
STATS = ROOT / "paper" / "tables" / "dataset_stats.json"
FIG = ROOT / "paper" / "figures"


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def fig_accuracy_latency(data) -> None:
    summary = data["summary"]["overall"]
    configs = list(summary.keys())
    acc = [summary[c]["accuracy_pct"] for c in configs]
    lat = [summary[c]["mean_latency_s"] for c in configs]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.6))
    ax1.bar(configs, acc, color=["#6b7280", "#2563eb", "#16a34a"])
    ax1.set_ylabel("Overall accuracy (%)")
    ax1.set_ylim(0, 100)
    ax1.set_title("Accuracy by configuration")
    for i, v in enumerate(acc):
        ax1.text(i, v + 1.5, f"{v:.0f}", ha="center", fontsize=9)

    ax2.bar(configs, lat, color=["#6b7280", "#2563eb", "#16a34a"])
    ax2.set_ylabel("Mean latency (s/question)")
    ax2.set_title("Cost by configuration")
    for i, v in enumerate(lat):
        ax2.text(i, v + 0.05 * max(lat), f"{v:.1f}", ha="center", fontsize=9)
    for ax in (ax1, ax2):
        ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    fig.savefig(FIG / "fig_accuracy_latency.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig_per_type(data) -> None:
    per_type = data["summary"]["per_type"]
    configs = list(data["summary"]["overall"].keys())
    types = list(per_type.keys())

    def frac(cell):
        a, b = cell.split("/")
        return 100 * int(a) / int(b) if int(b) else 0.0

    import numpy as np

    x = np.arange(len(types))
    width = 0.8 / len(configs)
    colors = {"single_shot": "#6b7280", "graph_only": "#2563eb", "hybrid": "#16a34a"}
    fig, ax = plt.subplots(figsize=(8.5, 4))
    for i, c in enumerate(configs):
        vals = [frac(per_type[t][c]) for t in types]
        ax.bar(x + i * width, vals, width, label=c, color=colors.get(c, None))
    ax.set_xticks(x + width * (len(configs) - 1) / 2)
    ax.set_xticklabels([f"{t}\n(n={per_type[t]['n']})" for t in types], fontsize=8)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Per-type accuracy by configuration")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig_per_type_accuracy.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig_fusion_provenance(data) -> None:
    fusion = data["summary"].get("fusion", {})
    src = fusion.get("final_answer_source_counts", {})
    if not src:
        return
    labels = list(src.keys())
    sizes = list(src.values())
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.pie(sizes, labels=[f"{l}\n({n})" for l, n in zip(labels, sizes)], autopct="%1.0f%%",
           colors=["#16a34a", "#2563eb", "#9333ea", "#ea580c"][: len(labels)])
    ax.set_title("Hybrid final-answer provenance source")
    fig.tight_layout()
    fig.savefig(FIG / "fig_fusion_provenance.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig_graph_coverage(stats) -> None:
    per = sorted(stats["per_diagram"], key=lambda d: int(d["diagram"].split(".")[0]))
    names = [d["diagram"].replace(".png", "") for d in per]
    nodes = [d["cached_graph_nodes"] or 0 for d in per]
    edges = [d["cached_graph_edges"] or 0 for d in per]
    import numpy as np

    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.bar(x - 0.2, nodes, 0.4, label="graph nodes", color="#2563eb")
    ax.bar(x + 0.2, edges, 0.4, label="graph edges", color="#ea580c")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8)
    ax.set_xlabel("diagram")
    ax.set_ylabel("count")
    ax.set_title("Per-diagram graph size (0 = empty graph / out-of-vocabulary notation)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig_graph_coverage.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    data = load(ABL)
    stats = load(STATS)
    if "summary" in data:
        fig_accuracy_latency(data)
        fig_per_type(data)
        fig_fusion_provenance(data)
    fig_graph_coverage(stats)
    print(f"Wrote figures to {FIG.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
