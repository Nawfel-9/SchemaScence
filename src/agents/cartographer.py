"""Cuts large drawings into overlapping tiles, and puts the detections back together."""

from __future__ import annotations

from typing import Any

from PIL import Image

from src.common import iou


def tile_image(
    image: Image.Image,
    tile_size: int = 768,
    overlap: float = 0.2,
) -> list[dict[str, Any]]:
    """Cut the drawing into squares, or return it whole when it is small enough."""
    width, height = image.size
    if width <= tile_size and height <= tile_size:
        return [
            {
                "tile_id": "t_00_00",
                "image": image.copy(),
                "x1": 0,
                "y1": 0,
                "x2": width,
                "y2": height,
            }
        ]

    stride = max(1, int(round(tile_size * (1 - overlap))))
    x_starts = _tile_starts(width, tile_size, stride)
    y_starts = _tile_starts(height, tile_size, stride)

    tiles: list[dict[str, Any]] = []
    for row, y1 in enumerate(y_starts):
        for col, x1 in enumerate(x_starts):
            x2 = min(x1 + tile_size, width)
            y2 = min(y1 + tile_size, height)
            crop = image.crop((x1, y1, x2, y2))
            tile = _pad_tile(crop, tile_size)
            tiles.append(
                {
                    "tile_id": f"t_{row:02d}_{col:02d}",
                    "image": tile,
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                }
            )

    return tiles


def bbox_tile_to_full(bbox_percent: list[float], tile: dict[str, Any]) -> list[int]:
    """Convert a box in percent of a tile to pixels of the complete drawing."""
    width, height = tile["image"].size
    x1, y1, x2, y2 = bbox_percent
    # Small tiles are padded with white, so a box can go past the edge of the drawing.
    return [
        min(tile["x2"], round(tile["x1"] + x1 / 100 * width)),
        min(tile["y2"], round(tile["y1"] + y1 / 100 * height)),
        min(tile["x2"], round(tile["x1"] + x2 / 100 * width)),
        min(tile["y2"], round(tile["y1"] + y2 / 100 * height)),
    ]


def merge_detections(
    tile_results: list[tuple[dict[str, Any], list[dict[str, Any]]]],
    iou_threshold: float = 0.4,
) -> list[dict[str, Any]]:
    """Gather the detections of all tiles, and keep the surest one where they overlap."""
    merged: list[dict[str, Any]] = []
    for tile, detections in tile_results:
        for detection in detections:
            item = dict(detection)
            item["bbox_percent"] = [float(value) for value in detection["bbox"]]
            item["bbox_absolute"] = bbox_tile_to_full(detection["bbox"], tile)
            item["tile_id"] = tile["tile_id"]
            _insert_detection(merged, item, iou_threshold)
    return sorted(
        merged, key=lambda item: (item["bbox_absolute"][1], item["bbox_absolute"][0], -item["confidence"])
    )


def _tile_starts(length: int, tile_size: int, stride: int) -> list[int]:
    if length <= tile_size:
        return [0]

    starts = [0]
    edge_start = length - tile_size
    while starts[-1] < edge_start:
        next_start = starts[-1] + stride
        if next_start + tile_size >= length:
            next_start = edge_start
        if next_start == starts[-1]:
            break
        starts.append(next_start)
    return starts


def _pad_tile(tile: Image.Image, tile_size: int) -> Image.Image:
    if tile.size == (tile_size, tile_size):
        return tile
    white = {"RGBA": (255, 255, 255, 255), "LA": (255, 255), "L": 255, "P": 255}.get(tile.mode, (255, 255, 255))
    padded = Image.new(tile.mode, (tile_size, tile_size), white)
    if tile.mode == "RGBA":
        padded.alpha_composite(tile, (0, 0))
    else:
        padded.paste(tile, (0, 0))
    return padded


def _insert_detection(merged: list[dict[str, Any]], detection: dict[str, Any], iou_threshold: float) -> None:
    for index, existing in enumerate(merged):
        same_type = detection["symbol_type"] == existing["symbol_type"]
        if same_type and iou(detection["bbox_absolute"], existing["bbox_absolute"]) > iou_threshold:
            if detection["confidence"] > existing["confidence"]:
                merged[index] = detection
            return
    merged.append(detection)
