"""Pictures of the detected symbols and of the graph, shown in the web page."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import networkx as nx
from matplotlib.figure import Figure
from PIL import Image, ImageDraw, ImageFont

PALETTE = [
    "#dc2626",
    "#2563eb",
    "#16a34a",
    "#9333ea",
    "#ea580c",
    "#0891b2",
    "#be123c",
    "#4f46e5",
    "#65a30d",
    "#a16207",
]


def draw_detections(image: Image.Image, detections: list[dict[str, Any]], path: Path) -> None:
    """Save the drawing with a colored box around each symbol, and a legend."""
    output = image.convert("RGB")
    draw = ImageDraw.Draw(output)
    font = ImageFont.load_default()
    colors = _colors(item["symbol_type"] for item in detections)
    for item in detections:
        box = item["bbox_absolute"]
        color = colors[item["symbol_type"]]
        text = f"{item['symbol_type']} {item['label']}".strip()
        draw.rectangle(box, outline=color, width=3)
        _draw_label(draw, _label_position(box, text, draw, font), text, color, font)
    _draw_legend(draw, colors, font)
    path.parent.mkdir(parents=True, exist_ok=True)
    output.save(path)


def draw_graph(graph: dict[str, list[dict[str, Any]]], path: Path) -> None:
    """Save a picture of the graph returned by graph_to_dict()."""
    # Figure is used without pyplot, which is not safe in the threads of a web server.
    figure = Figure(figsize=(10, 7), layout="tight")
    axes = figure.subplots()
    axes.axis("off")
    nodes = {node["id"]: node for node in graph["nodes"]}
    if not nodes:
        axes.text(0.5, 0.5, "No graph nodes", ha="center", va="center")
    else:
        links = nx.Graph()
        links.add_nodes_from(nodes)
        links.add_edges_from((edge["source"], edge["target"]) for edge in graph["edges"])
        colors = _colors(node["symbol_type"] for node in nodes.values())
        layout = nx.spring_layout(links, seed=42)
        nx.draw_networkx_nodes(links, layout, ax=axes, node_size=1300, edgecolors="#111827", linewidths=1,
                               node_color=[colors[node["symbol_type"]] for node in nodes.values()])
        nx.draw_networkx_edges(links, layout, ax=axes, width=2, edge_color="#6b7280")
        nx.draw_networkx_labels(links, layout, ax=axes, font_size=8,
                                labels={key: node["label"] or node["symbol_type"] for key, node in nodes.items()})
        nx.draw_networkx_edge_labels(links, layout, ax=axes, font_size=7, edge_labels={
            (edge["source"], edge["target"]): edge["connection_type"] for edge in graph["edges"]})
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, bbox_inches="tight", dpi=160)


def _colors(symbol_types: Any) -> dict[str, str]:
    return {name: PALETTE[index % len(PALETTE)] for index, name in enumerate(sorted(set(symbol_types)))}


def _draw_label(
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


def _label_position(
    box: list[int],
    text: str,
    draw: ImageDraw.ImageDraw,
    font: ImageFont.ImageFont,
) -> tuple[int, int]:
    x = box[0] + 3
    y = max(0, box[1] - 16)
    text_box = draw.textbbox((x, y), text, font=font)
    legend_region = (0, 0, 180, 90)
    overlaps_legend = not (
        text_box[2] < legend_region[0]
        or text_box[0] > legend_region[2]
        or text_box[3] < legend_region[1]
        or text_box[1] > legend_region[3]
    )
    if overlaps_legend:
        y = box[3] + 4
    return (x, y)


def _draw_legend(
    draw: ImageDraw.ImageDraw,
    color_map: dict[str, str],
    font: ImageFont.ImageFont,
) -> None:
    if not color_map:
        return

    padding = 8
    swatch = 12
    row_height = 18
    x = 12
    y = 12
    title = "Legend"
    rows = [title, *color_map.keys()]
    width = max(draw.textlength(row, font=font) for row in rows) + padding * 3 + swatch
    height = padding * 2 + row_height * len(rows)
    draw.rectangle([x, y, x + width, y + height], fill="white", outline="#111827", width=1)
    draw.text((x + padding, y + padding), title, fill="#111827", font=font)

    for index, (symbol_type, color) in enumerate(color_map.items(), start=1):
        row_y = y + padding + row_height * index
        draw.rectangle([x + padding, row_y + 2, x + padding + swatch, row_y + 2 + swatch], fill=color, outline=color)
        draw.text((x + padding * 2 + swatch, row_y), symbol_type, fill="#111827", font=font)
