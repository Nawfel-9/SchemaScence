"""Runs the complete pipeline: symbols, graph, answer from the graph, answer from the whole picture."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PIL import Image

if __package__ in {None, ""}:  # started as python src/orchestrator.py
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agents.connector import build_graph, graph_to_dict
from src.agents.reasoner import answer_question
from src.agents.spotter import spot_all_symbols
from src.baseline import baseline_answer
from src.common import CACHE_DIR, file_md5, resolve_image


def schemasense(
    image_path: str | Path,
    question: str,
    use_cache: bool = True,
    use_hybrid: bool = True,
    on_step: Callable[[str], None] = lambda step: None,
) -> dict[str, Any]:
    """
    Answer a question about a drawing, and return the answer with all its evidence.

    use_hybrid=False stops after the answer from the graph.
    on_step is called with the name of each step when it starts.
    """
    started = time.perf_counter()
    image_file = resolve_image(image_path)
    with Image.open(image_file) as opened:
        image = opened.copy()

    detections, graph, digest, cache_hit, timing = _read_drawing(image_file, image, use_cache, on_step)

    on_step("Reasoner")
    reasoning_started = time.perf_counter()
    graph_answer = answer_question(question, graph, image)
    answer, visual_answer = graph_answer, None
    if use_hybrid:
        on_step("Answer")
        visual_answer = baseline_answer(image, question)
        # The whole picture was right more often than the graph (experiments/results/),
        # so the graph's answer is only used when the picture gives none.
        if visual_answer["answer"].lower() not in {"", "unknown", "none"}:
            answer = {
                **visual_answer,
                "reasoning": "Full-image visual fallback from the local VLM baseline.",
                "used_image_lookup": True,
            }

    finished = time.perf_counter()
    timing["reasoning_seconds"] = finished - reasoning_started
    timing["visual_fallback_seconds"] = visual_answer["elapsed_seconds"] if visual_answer else 0.0
    timing["total_seconds"] = finished - started
    return {
        "answer": answer["answer"],
        "reasoning": answer["reasoning"],
        "confidence": answer["confidence"],
        "used_image_lookup": answer["used_image_lookup"],
        "answer_source": "graph" if answer is graph_answer else "visual_fallback",
        "graph_answer": graph_answer,
        "visual_answer": visual_answer,
        "graph_stats": {"nodes": graph.number_of_nodes(), "edges": graph.number_of_edges()},
        "n_detections": len(detections),
        "detections": detections,
        "graph": graph_to_dict(graph),
        "image_hash": digest,
        "timing": {name: round(seconds, 3) for name, seconds in timing.items()},
        "cache_hit": cache_hit,
        "connector_warnings": graph.graph["warnings"],
        "connector_queries": graph.graph["queries"],
    }


def _read_drawing(image_file: Path, image: Image.Image, use_cache: bool, on_step: Callable[[str], None]) -> tuple:
    """Symbols and graph of a drawing. They do not depend on the question, so they are saved."""
    digest = file_md5(image_file)
    detections_path = CACHE_DIR / f"{digest}_detections.json"
    graph_path = CACHE_DIR / f"{digest}_graph.pkl"
    if use_cache and detections_path.exists() and graph_path.exists():
        detections = json.loads(detections_path.read_text(encoding="utf-8"))
        graph = pickle.loads(graph_path.read_bytes())
        return detections, graph, digest, True, {"spotting_seconds": 0.0, "graph_seconds": 0.0}

    on_step("Spotter")
    started = time.perf_counter()
    detections = spot_all_symbols(image)
    spotted = time.perf_counter()
    on_step("Connector")
    graph = build_graph(image, detections)
    timing = {"spotting_seconds": spotted - started, "graph_seconds": time.perf_counter() - spotted}

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    detections_path.write_text(json.dumps(detections, indent=2), encoding="utf-8")
    graph_path.write_bytes(pickle.dumps(graph))
    return detections, graph, digest, False, timing


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Answer a question about a diagram.")
    parser.add_argument("--image", required=True, help="Path to a diagram image.")
    parser.add_argument("--question", required=True, help="Question to answer about the diagram.")
    parser.add_argument("--no-cache", action="store_true", help="Find the symbols and links again.")
    parser.add_argument("--no-hybrid", action="store_true", help="Stop after the answer from the graph.")
    args = parser.parse_args()
    result = schemasense(args.image, args.question, use_cache=not args.no_cache, use_hybrid=not args.no_hybrid)
    print(json.dumps(result, indent=2))
