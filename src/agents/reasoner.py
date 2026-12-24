"""Answers a question from the graph, looking at the drawing again when the graph is not enough."""

from __future__ import annotations

from typing import Any

import networkx as nx
from PIL import Image

from src.agents.connector import graph_to_text
from src.common import confidence_of
from src.vlm import ask_vlm_json


def answer_question(
    question: str,
    graph: nx.Graph,
    image: Image.Image,
    max_reflections: int = 2,
) -> dict[str, Any]:
    reasoning: list[str] = []
    lookups = 0
    try:
        graph_text = graph_to_text(graph)
        result = _ask_graph_only(question, graph_text)
        reasoning.append(_text(result, "reasoning"))
        target = _text(result, "lookup_target")

        while _text(result, "action").lower() != "answer":
            if lookups == max_reflections:
                return _payload("unknown", 0.0, reasoning, lookups)
            lookups += 1
            nodes = _match_nodes(graph, target)
            excerpt = _graph_excerpt(graph, nodes) if nodes else graph_text
            result = _ask_visual_lookup(question, target, excerpt, _crop_for_lookup(image, graph, nodes), bool(nodes))
            reasoning.append(_text(result, "reasoning"))
            target = _text(result, "lookup_target") or target

        return _payload(_text(result, "answer") or "unknown", confidence_of(result.get("confidence")), reasoning, lookups)
    except Exception as exc:  # the answer from the complete picture can still be used
        return _payload("unknown", 0.0, [f"Reasoner failed safely: {str(exc).splitlines()[0]}"], 0)


def _payload(answer: str, confidence: float, reasoning: list[str], lookups: int) -> dict[str, Any]:
    return {
        "answer": answer,
        "reasoning": " ".join(part for part in reasoning if part) or "Not enough evidence in the graph/crop.",
        "used_image_lookup": lookups > 0,
        "n_reflections": lookups,
        "confidence": confidence,
    }


def _text(result: dict[str, Any], key: str) -> str:
    return str(result.get(key) or "").strip()


def _ask_graph_only(question: str, graph_text: str) -> dict[str, Any]:
    prompt = f"""You are an expert process engineer analyzing a diagram.
You have a structural graph of the diagram components.
Use the graph to answer questions. If the graph does not contain enough information, request a visual lookup.

GRAPH DESCRIPTION:
{graph_text}

QUESTION: {question}

Instructions:
- If you can answer from the graph alone, return:
  {{"action": "answer", "answer": "...", "confidence": 0.9, "reasoning": "..."}}
- If you need to look at the image, return:
  {{"action": "lookup", "lookup_target": "node label or region description", "reasoning": "why you need to look"}}
Return ONLY JSON."""
    result = ask_vlm_json(prompt, retries=1, max_tokens=512)
    return result if isinstance(result, dict) else {}


def _ask_visual_lookup(
    question: str,
    lookup_target: str,
    graph_excerpt: str,
    crop: Image.Image,
    is_region: bool,
) -> dict[str, Any]:
    scope = "diagram region" if is_region else "full diagram"
    prompt = f"""Given this {scope} of the diagram, answer: {question}

Lookup target: {lookup_target or "unspecified"}

Context from graph:
{graph_excerpt}

Return JSON:
{{"action": "answer", "answer": "...", "confidence": 0.8, "reasoning": "..."}}"""
    result = ask_vlm_json(prompt, image=crop, retries=1, max_tokens=512)
    return result if isinstance(result, dict) else {}


def _match_nodes(graph: nx.Graph, lookup_target: str) -> list[Any]:
    """Nodes that best match the text of the request, or none when nothing matches."""
    target = lookup_target.casefold().strip()
    if not target or graph.number_of_nodes() == 0:
        return []

    target_tokens = _tokens(target)
    scored: list[tuple[float, Any]] = []
    for node, data in graph.nodes(data=True):
        label = str(data.get("label", "")).casefold()
        symbol_type = str(data.get("symbol_type", "")).casefold()
        haystack = f"{node} {label} {symbol_type}".strip()
        haystack_tokens = _tokens(haystack)
        score = 0.0

        if target in haystack:
            score += 3.0
        if label and label in target:
            score += 2.5
        if symbol_type and symbol_type in target:
            score += 1.5
        if f"node {node}" in target or str(node) == target:
            score += 4.0
        if target_tokens:
            score += len(target_tokens & haystack_tokens) / len(target_tokens)

        scored.append((score, node))

    best_score = max(score for score, _ in scored)
    return [node for score, node in scored if score == best_score] if best_score > 0 else []


def _crop_for_lookup(image: Image.Image, graph: nx.Graph, nodes: list[Any], expansion: float = 0.8) -> Image.Image:
    """The region around the nodes, or the complete drawing when there are none."""
    if not nodes:
        return image

    boxes = [graph.nodes[node]["bbox"] for node in nodes]
    x1 = min(box[0] for box in boxes)
    y1 = min(box[1] for box in boxes)
    x2 = max(box[2] for box in boxes)
    y2 = max(box[3] for box in boxes)
    width = max(1, x2 - x1)
    height = max(1, y2 - y1)
    expand_x = int(round(width * expansion))
    expand_y = int(round(height * expansion))
    crop_box = (
        max(0, x1 - expand_x),
        max(0, y1 - expand_y),
        min(image.width, x2 + expand_x),
        min(image.height, y2 + expand_y),
    )
    return image.crop(crop_box)


def _graph_excerpt(graph: nx.Graph, nodes: list[Any]) -> str:
    lines: list[str] = []
    included = set(nodes)
    for node in nodes:
        included.update(graph.neighbors(node))

    for node in sorted(included, key=str):
        data = graph.nodes[node]
        label = data.get("label") or ""
        neighbors = []
        for neighbor in sorted(graph.neighbors(node), key=str):
            if neighbor in included:
                neighbor_type = graph.nodes[neighbor].get("symbol_type", "unknown")
                neighbors.append(f"Node {neighbor} [{neighbor_type}]")
        connected = ", ".join(neighbors) if neighbors else "none"
        lines.append(f"Node {node} [{data.get('symbol_type', 'unknown')}] label={label}: connected to {connected}")
    return "\n".join(lines)


def _tokens(value: str) -> set[str]:
    return {token for token in value.replace("_", " ").replace("-", " ").split() if token}
