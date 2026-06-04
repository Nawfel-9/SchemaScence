"""Reproducible, VLM-free descriptive statistics for the SchemaSense benchmark.

Computes, from the actual workspace files only:
  * question-type / difficulty / per-diagram counts (data/questions.json),
  * diagram image size, file size, and ink-density complexity proxies,
  * cached detection counts and graph node/edge counts per diagram
    (data/cache/, keyed by image MD5 as the orchestrator does).

Outputs:
  paper/tables/dataset_stats.json   machine-readable summary
  paper/tables/dataset_stats.md     human-readable tables

No network and no VLM calls are made. Numbers are derived only from files on
disk, so the script is fully reproducible:

    conda run -n SS python experiments/dataset_stats.py
"""
from __future__ import annotations

import hashlib
import json
import pickle
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = ROOT / "data" / "questions.json"
DIAGRAMS = ROOT / "data" / "diagrams"
CACHE = ROOT / "data" / "cache"
OUT_JSON = ROOT / "paper" / "tables" / "dataset_stats.json"
OUT_MD = ROOT / "paper" / "tables" / "dataset_stats.md"


def md5_file(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ink_density(path: Path) -> float:
    """Fraction of dark pixels after compositing on white -- a layout-complexity proxy.

    Transparency is flattened onto a white background first, mirroring the image
    transport path in src/vlm.py, so transparent PNGs are not counted as all-ink.
    """
    with Image.open(path) as opened:
        if opened.mode in {"RGBA", "LA"} or (opened.mode == "P" and "transparency" in opened.info):
            rgba = opened.convert("RGBA")
            background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            background.alpha_composite(rgba)
            gray = np.asarray(background.convert("L"))
        else:
            gray = np.asarray(opened.convert("L"))
    threshold = 200
    return float((gray < threshold).mean())


def main() -> None:
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))

    by_type = Counter(q.get("type", "unknown") for q in questions)
    by_difficulty = Counter(q.get("difficulty", "unknown") for q in questions)
    by_diagram = Counter(q.get("diagram", "?") for q in questions)
    type_by_difficulty: dict[str, Counter] = defaultdict(Counter)
    for q in questions:
        type_by_difficulty[q.get("type", "unknown")][q.get("difficulty", "unknown")] += 1

    diagrams = sorted(
        (p for p in DIAGRAMS.glob("*.png")),
        key=lambda p: int(p.stem) if p.stem.isdigit() else 1 << 30,
    )

    per_diagram = []
    for path in diagrams:
        with Image.open(path) as im:
            width, height = im.size
        h = md5_file(path)
        det_path = CACHE / f"{h}_detections.json"
        graph_path = CACHE / f"{h}_graph.pkl"
        n_det = None
        symbol_types: dict[str, int] = {}
        if det_path.exists():
            dets = json.loads(det_path.read_text(encoding="utf-8"))
            n_det = len(dets)
            symbol_types = dict(Counter(d.get("symbol_type", "?") for d in dets))
        n_nodes = n_edges = None
        if graph_path.exists():
            with graph_path.open("rb") as fh:
                g = pickle.load(fh)
            n_nodes = g.number_of_nodes()
            n_edges = g.number_of_edges()
        per_diagram.append(
            {
                "diagram": path.name,
                "width": width,
                "height": height,
                "megapixels": round(width * height / 1e6, 3),
                "needs_tiling_768": bool(width > 768 or height > 768),
                "ink_density": round(ink_density(path), 4),
                "md5": h,
                "cached_detections": n_det,
                "cached_graph_nodes": n_nodes,
                "cached_graph_edges": n_edges,
                "symbol_types": symbol_types,
            }
        )

    cached = [d for d in per_diagram if d["cached_graph_nodes"] is not None]
    summary = {
        "n_questions": len(questions),
        "n_diagrams": len(diagrams),
        "questions_per_type": dict(by_type),
        "questions_per_difficulty": dict(by_difficulty),
        "questions_per_diagram": dict(by_diagram),
        "type_by_difficulty": {k: dict(v) for k, v in type_by_difficulty.items()},
        "image_size": {
            "width_min": min(d["width"] for d in per_diagram),
            "width_max": max(d["width"] for d in per_diagram),
            "height_min": min(d["height"] for d in per_diagram),
            "height_max": max(d["height"] for d in per_diagram),
            "n_needing_tiling_768": sum(d["needs_tiling_768"] for d in per_diagram),
        },
        "cache_coverage": {
            "diagrams_with_cached_graph": len(cached),
            "graph_nodes_min": min((d["cached_graph_nodes"] for d in cached), default=None),
            "graph_nodes_max": max((d["cached_graph_nodes"] for d in cached), default=None),
            "graph_nodes_mean": round(
                sum(d["cached_graph_nodes"] for d in cached) / len(cached), 2
            )
            if cached
            else None,
            "graph_edges_min": min((d["cached_graph_edges"] for d in cached), default=None),
            "graph_edges_max": max((d["cached_graph_edges"] for d in cached), default=None),
            "graph_edges_mean": round(
                sum(d["cached_graph_edges"] for d in cached) / len(cached), 2
            )
            if cached
            else None,
            "n_empty_graphs": sum(1 for d in cached if d["cached_graph_nodes"] == 0),
        },
        "per_diagram": per_diagram,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = ["# Dataset and cached-artifact statistics", ""]
    lines.append(f"- Questions: **{summary['n_questions']}**, diagrams: **{summary['n_diagrams']}**")
    lines.append(
        f"- Image width range: {summary['image_size']['width_min']}-{summary['image_size']['width_max']} px; "
        f"height range: {summary['image_size']['height_min']}-{summary['image_size']['height_max']} px"
    )
    lines.append(
        f"- Diagrams exceeding 768 px on a side (tiling activates): "
        f"{summary['image_size']['n_needing_tiling_768']}/{summary['n_diagrams']}"
    )
    lines.append("")
    lines.append("## Questions per type")
    lines.append("")
    lines.append("| Type | N |")
    lines.append("|---|---:|")
    for k, v in sorted(by_type.items()):
        lines.append(f"| {k} | {v} |")
    lines.append("")
    lines.append("## Questions per difficulty")
    lines.append("")
    lines.append("| Difficulty | N |")
    lines.append("|---|---:|")
    for k, v in sorted(by_difficulty.items()):
        lines.append(f"| {k} | {v} |")
    lines.append("")
    lines.append("## Per-diagram image and cached-artifact statistics")
    lines.append("")
    lines.append("| Diagram | W×H | MP | Tiling | Ink density | Cached det. | Graph nodes | Graph edges |")
    lines.append("|---|---|---:|:--:|---:|---:|---:|---:|")
    for d in per_diagram:
        lines.append(
            "| {dg} | {w}×{h} | {mp} | {tile} | {ink} | {det} | {nodes} | {edges} |".format(
                dg=d["diagram"],
                w=d["width"],
                h=d["height"],
                mp=d["megapixels"],
                tile="yes" if d["needs_tiling_768"] else "no",
                ink=d["ink_density"],
                det="-" if d["cached_detections"] is None else d["cached_detections"],
                nodes="-" if d["cached_graph_nodes"] is None else d["cached_graph_nodes"],
                edges="-" if d["cached_graph_edges"] is None else d["cached_graph_edges"],
            )
        )
    lines.append("")
    cc = summary["cache_coverage"]
    lines.append(
        f"Cached graphs available for {cc['diagrams_with_cached_graph']}/{summary['n_diagrams']} diagrams; "
        f"graph nodes mean={cc['graph_nodes_mean']} (range {cc['graph_nodes_min']}-{cc['graph_nodes_max']}), "
        f"edges mean={cc['graph_edges_mean']} (range {cc['graph_edges_min']}-{cc['graph_edges_max']}); "
        f"empty graphs (0 nodes): {cc['n_empty_graphs']}."
    )
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary["cache_coverage"], indent=2))
    print(f"Wrote {OUT_JSON.relative_to(ROOT)} and {OUT_MD.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
