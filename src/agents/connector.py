"""Builds the graph of a drawing: one node per symbol, one edge per pipe, wire or line."""

from __future__ import annotations

from typing import Any

import networkx as nx
from PIL import Image, ImageDraw, ImageFont

from src.vlm import ask_vlm_json


def build_graph(image: Image.Image, detections: list[dict[str, Any]]) -> nx.Graph:
    """Ask the model, for each symbol, which of its neighbours it is connected to."""
    graph = nx.Graph()
    for index, detection in enumerate(detections):
        graph.add_node(
            index,
            symbol_type=detection["symbol_type"],
            label=detection["label"],
            bbox=detection["bbox_absolute"],
            confidence=detection["confidence"],
        )

    warnings: list[str] = []
    queried = 0
    for target_id, detection in enumerate(detections):
        context = _context_window(detection["bbox_absolute"], image.size)
        candidates = [
            (node_id, other)
            for node_id, other in enumerate(detections)
            if node_id != target_id and _intersects(context, other["bbox_absolute"])
        ]
        if not candidates:
            continue

        crop = _annotated_context_crop(image, context, target_id, detection, candidates)
        queried += 1
        try:
            result = ask_vlm_json(
                _connection_prompt(target_id, detection, candidates), image=crop, retries=1, max_tokens=512
            )
        except Exception as exc:  # one failed question must not lose the rest of the graph
            warnings.append(f"node {target_id} query failed: {str(exc).splitlines()[0]}")
            continue
        for neighbor_id, connection_type in _parse_connections(result, candidates):
            _add_or_update_edge(graph, target_id, neighbor_id, connection_type)

    graph.graph["warnings"] = warnings
    graph.graph["queries"] = {"attempted": queried, "failed": len(warnings)}
    return graph


def graph_to_dict(g: nx.Graph) -> dict[str, list[dict[str, Any]]]:
    """Serialize graph to JSON-friendly structure."""
    return {
        "nodes": [{"id": str(node), **data} for node, data in g.nodes(data=True)],
        "edges": [{"source": str(source), "target": str(target), **data} for source, target, data in g.edges(data=True)],
    }


def graph_to_text(g: nx.Graph) -> str:
    """
    Compact text description for use in Reasoner prompts.
    Format:
      Node 0 [centrifugal_pump] label=P-101: connected to Node 1 [gate_valve], Node 5 [heat_exchanger]
      Node 1 [gate_valve] label=V-101: connected to Node 0 [centrifugal_pump], Node 2 [pipe_line]
    """
    lines: list[str] = []
    for node in sorted(g.nodes):
        data = g.nodes[node]
        label = data.get("label") or ""
        neighbors = []
        for neighbor in sorted(g.neighbors(node)):
            neighbor_type = g.nodes[neighbor].get("symbol_type", "unknown")
            neighbors.append(f"Node {neighbor} [{neighbor_type}]")
        connected = ", ".join(neighbors) if neighbors else "none"
        lines.append(f"Node {node} [{data.get('symbol_type', 'unknown')}] label={label}: connected to {connected}")
    return "\n".join(lines)


def _context_window(
    bbox: list[int],
    image_size: tuple[int, int],
    expansion: float = 0.6,
) -> tuple[int, int, int, int]:
    width, height = image_size
    x1, y1, x2, y2 = bbox
    box_width = max(1, x2 - x1)
    box_height = max(1, y2 - y1)
    expand_x = int(round(box_width * expansion))
    expand_y = int(round(box_height * expansion))
    return (
        max(0, x1 - expand_x),
        max(0, y1 - expand_y),
        min(width, x2 + expand_x),
        min(height, y2 + expand_y),
    )


def _annotated_context_crop(
    image: Image.Image,
    context: tuple[int, int, int, int],
    target_id: int,
    target: dict[str, Any],
    candidates: list[tuple[int, dict[str, Any]]],
) -> Image.Image:
    crop = image.crop(context).convert("RGB")
    draw = ImageDraw.Draw(crop)
    font = ImageFont.load_default()
    offset_x, offset_y = context[0], context[1]

    for local_id, (node_id, detection) in enumerate(candidates, start=1):
        box = _local_box(detection["bbox_absolute"], offset_x, offset_y)
        draw.rectangle(box, outline="#2563eb", width=3)
        _draw_text_box(draw, (box[0] + 3, box[1] + 3), str(local_id), "#2563eb", font)

    target_box = _local_box(target["bbox_absolute"], offset_x, offset_y)
    draw.rectangle(target_box, outline="#dc2626", width=4)
    _draw_text_box(draw, (target_box[0] + 3, max(0, target_box[1] - 18)), f"★ target Node {target_id}", "#dc2626", font)
    return crop


def _connection_prompt(
    target_id: int,
    target: dict[str, Any],
    candidates: list[tuple[int, dict[str, Any]]],
) -> str:
    candidate_lines = []
    for local_id, (node_id, detection) in enumerate(candidates, start=1):
        label = str(detection.get("label", "")).strip()
        label_text = f", label={label}" if label else ""
        candidate_lines.append(f"{local_id}: Node {node_id} [{detection.get('symbol_type', 'unknown')}{label_text}]")

    target_label = str(target.get("label", "")).strip()
    target_label_text = f", label={target_label}" if target_label else ""
    return f"""In this engineering diagram region, determine direct connectivity.

The highlighted component marked with ★ is Node {target_id} [{target.get("symbol_type", "unknown")}{target_label_text}].

Numbered candidate components:
{chr(10).join(candidate_lines)}

Which of the numbered components are DIRECTLY connected to the highlighted component by a pipe, wire, or line?
Only include direct physical/diagram connections, not nearby unrelated symbols or text labels.

Return JSON exactly:
{{
  "connected_to": [list of numbers],
  "connection_types": ["pipe"|"wire"|"line"|"unknown"]
}}"""


def _parse_connections(
    result: dict[str, Any] | list[Any],
    candidates: list[tuple[int, dict[str, Any]]],
) -> list[tuple[int, str]]:
    if not isinstance(result, dict):
        return []

    local_to_node = {local_id: node_id for local_id, (node_id, _) in enumerate(candidates, start=1)}
    connected_to = result.get("connected_to", [])
    connection_types = result.get("connection_types", [])
    if not isinstance(connected_to, list):
        return []
    if not isinstance(connection_types, list):
        connection_types = []

    parsed: list[tuple[int, str]] = []
    for index, raw_local_id in enumerate(connected_to):
        local_id = _as_int(raw_local_id)
        if local_id not in local_to_node:
            continue
        connection_type = _normalize_connection_type(connection_types[index] if index < len(connection_types) else "unknown")
        parsed.append((local_to_node[local_id], connection_type))
    return parsed


def _add_or_update_edge(graph: nx.Graph, source: int, target: int, connection_type: str) -> None:
    if source == target:
        return
    if graph.has_edge(source, target):
        existing = graph.edges[source, target].get("connection_type", "unknown")
        if existing == "unknown" and connection_type != "unknown":
            graph.edges[source, target]["connection_type"] = connection_type
        return
    graph.add_edge(source, target, connection_type=connection_type)


def _draw_text_box(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    color: str,
    font: ImageFont.ImageFont,
) -> None:
    text_box = draw.textbbox(xy, text, font=font)
    draw.rectangle(
        [text_box[0] - 2, text_box[1] - 2, text_box[2] + 2, text_box[3] + 2],
        fill="white",
        outline=color,
    )
    draw.text(xy, text, fill=color, font=font)


def _local_box(bbox: list[int], offset_x: int, offset_y: int) -> list[int]:
    return [bbox[0] - offset_x, bbox[1] - offset_y, bbox[2] - offset_x, bbox[3] - offset_y]


def _intersects(a: tuple[int, int, int, int] | list[int], b: tuple[int, int, int, int] | list[int]) -> bool:
    return max(a[0], b[0]) < min(a[2], b[2]) and max(a[1], b[1]) < min(a[3], b[3])


def _as_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _normalize_connection_type(value: Any) -> str:
    normalized = str(value or "unknown").strip().lower()
    return normalized if normalized in {"pipe", "wire", "line", "unknown"} else "unknown"
