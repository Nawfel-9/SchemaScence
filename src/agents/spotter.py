"""Finds the symbols of a drawing with the model, then adjusts their boxes to the drawn shapes."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageStat

from src.agents.cartographer import merge_detections, tile_image
from src.common import iou
from src.vlm import ask_vlm_json

CONFIDENCE_THRESHOLD = 0.3
# Smallest box kept, in percent of the tile.
MIN_BBOX_SIDE_PERCENT = 0.35
MIN_BBOX_AREA_PERCENT = 0.25


SYMBOL_TYPES = {
    "pid": [
        "gate_valve",
        "globe_valve",
        "check_valve",
        "ball_valve",
        "butterfly_valve",
        "control_valve",
        "safety_relief_valve",
        "centrifugal_pump",
        "positive_displacement_pump",
        "compressor",
        "turbine",
        "heat_exchanger",
        "vessel_tank",
        "column_tower",
        "filter_strainer",
        "flow_meter",
        "pressure_indicator",
        "temperature_indicator",
        "level_indicator",
        "flow_controller",
        "pressure_controller",
        "motor",
        "pipe_line",
    ],
    "electrical": [
        "resistor",
        "capacitor",
        "inductor",
        "diode",
        "transistor",
        "voltage_source",
        "current_source",
        "ground",
        "switch",
        "transformer",
        "motor",
        "generator",
        "op_amp",
        "logic_gate",
    ],
    "hydraulic": [
        "hydraulic_pump",
        "hydraulic_motor",
        "hydraulic_cylinder",
        "directional_valve",
        "check_valve",
        "pressure_relief_valve",
        "filter",
        "reservoir",
        "accumulator",
        "flow_control_valve",
    ],
}

# Each name once, in order: some symbols belong to several kinds of drawing.
CANONICAL_SYMBOLS = list(dict.fromkeys(name for group in SYMBOL_TYPES.values() for name in group))

REFINABLE_SYMBOL_TYPES = {
    "motor",
    "pressure_indicator",
    "temperature_indicator",
    "level_indicator",
    "flow_meter",
    "vessel_tank",
    "centrifugal_pump",
    "positive_displacement_pump",
}

SYMBOL_ALIASES = {
    "tank": "vessel_tank",
    "vessel": "vessel_tank",
    "vessel_or_tank": "vessel_tank",
    "pressure_gauge": "pressure_indicator",
    "pressure_instrument": "pressure_indicator",
    "temperature_instrument": "temperature_indicator",
    "level_instrument": "level_indicator",
    "flow_indicator": "flow_meter",
    "pump": "centrifugal_pump",
    "relief_valve": "safety_relief_valve",
    "safety_valve": "safety_relief_valve",
    "pipeline": "pipe_line",
    "pipe": "pipe_line",
}


@dataclass(frozen=True)
class ShapeCandidate:
    bbox: tuple[float, float, float, float]
    kind: str
    area: float
    aspect: float
    fill: float
    radius: float = 0.0
    horizontal_density: float = 0.0
    vertical_density: float = 0.0


def spot_all_symbols(image: Image.Image) -> list[dict[str, Any]]:
    """Find the symbols of a complete drawing, tile by tile."""
    return merge_detections([(tile, spot_symbols(tile["image"])) for tile in tile_image(image)])


def spot_symbols(image: Image.Image) -> list[dict[str, Any]]:
    """Find the symbols of one tile. Boxes are in percent of the tile."""
    prompt = _build_prompt(CANONICAL_SYMBOLS)
    symbols = _refine_symbols_with_image(image, _post_process(ask_vlm_json(prompt, image=image, max_tokens=1536)))
    if not symbols and _image_stddev(image) > 10:
        # The tile is not blank, so it is worth a second look.
        prompt += (
            "\n\nLook again for small but clear engineering symbols. Return [] only if no "
            "canonical symbol is visible."
        )
        result = ask_vlm_json(prompt, image=image, retries=1, max_tokens=1536)
        symbols = _refine_symbols_with_image(image, _post_process(result))
    return symbols


def _build_prompt(symbol_list: list[str]) -> str:
    return f"""You are the SchemaSense Symbol Spotter agent.

Canonical symbol types:
{json.dumps(symbol_list, indent=2)}

Identify visible engineering symbols in the target image. Return ONLY valid JSON in this exact schema:
[
  {{
    "symbol_type": "gate_valve",
    "label": "V-101",
    "bbox": [x1, y1, x2, y2],
    "confidence": 0.85
  }}
]

Bounding-box coordinate contract:
- bbox MUST use normalized image coordinates from 0 to 1000.
- [0, 0] is the top-left of the target image and [1000, 1000] is the bottom-right.
- Do not use screen coordinates, pixels, crop coordinates, or percentages.
- Use tight boxes around the graphical symbol body only.
- Do not include surrounding label text, tag callout boxes, legend text, pipe lines, signal lines, or leader lines unless they are inside the symbol body.
- For a motor, box the circle containing "M"; do not include the word "Motor" or the vertical lead line.
- For pressure, temperature, level, and flow indicators, box the circular or oval instrument body.
- Level indicators often appear as oval bodies containing "L" and a numeric tag; include them when visible.
- For a tank or vessel, box the vessel body; do not include external nozzles, labels, or connected piping.
- For a centrifugal pump, box the pump body; do not confuse a nearby motor/manway circle for the pump.
- Ensure x1 < x2 and y1 < y2.

Do not copy the schema example unless that exact symbol is visible.
Do not return duplicate detections for the same visible symbol.
Return [] if no canonical engineering symbol is clearly visible.
If a symbol has no visible label, use an empty string for label.
Only include symbols you are reasonably confident about.
Use only symbol_type values from the canonical list."""


def _post_process(result: dict[str, Any] | list[Any]) -> list[dict[str, Any]]:
    """Keep the usable detections of the model's answer, with clean names and boxes."""
    symbols: list[dict[str, Any]] = []
    for item in _extract_symbol_items(result):
        if not isinstance(item, dict):
            continue
        symbol_type = _normalize_symbol_type(item.get("symbol_type"))
        bbox = _normalize_bbox(_extract_bbox(item))
        try:
            confidence = float(item.get("confidence", 0.0))
        except (TypeError, ValueError):
            continue
        if symbol_type not in CANONICAL_SYMBOLS or bbox is None or not confidence >= CONFIDENCE_THRESHOLD:
            continue
        symbols.append(
            {
                "symbol_type": symbol_type,
                "label": str(item.get("label", "")).strip(),
                "bbox": bbox,
                "confidence": round(confidence, 3),
            }
        )
    return _dedupe_symbols(symbols)


def _extract_symbol_items(result: dict[str, Any] | list[Any]) -> list[Any]:
    if isinstance(result, list):
        return result
    for key in ("symbols", "detections", "items", "objects"):
        value = result.get(key)
        if isinstance(value, list):
            return value
    return []


def _normalize_symbol_type(value: Any) -> str:
    name = re.sub(r"[^a-z0-9]+", "_", str(value or "").lower()).strip("_")
    return SYMBOL_ALIASES.get(name, name)


def _extract_bbox(item: dict[str, Any]) -> Any:
    for key in ("bbox", "box", "bounding_box"):
        if key in item:
            return item[key]
    return None


def _normalize_bbox(value: Any) -> list[float] | None:
    raw = _coerce_bbox_parts(value)
    if raw is None:
        return None

    percent_bbox = _to_percent_coordinates(raw)
    if percent_bbox is None:
        return None

    left, right = sorted((_clamp(percent_bbox[0]), _clamp(percent_bbox[2])))
    top, bottom = sorted((_clamp(percent_bbox[1]), _clamp(percent_bbox[3])))
    width = right - left
    height = bottom - top

    if width < MIN_BBOX_SIDE_PERCENT or height < MIN_BBOX_SIDE_PERCENT:
        return None
    if width * height < MIN_BBOX_AREA_PERCENT:
        return None

    return [round(left, 3), round(top, 3), round(right, 3), round(bottom, 3)]


def _coerce_bbox_parts(value: Any) -> list[float] | None:
    """Read a box written as a list or as one of the usual dictionaries."""
    try:
        if isinstance(value, dict):
            box = {str(key).lower(): float(number) for key, number in value.items()}
            if "width" in box:
                parts = [box["x"], box["y"], box["x"] + box["width"], box["y"] + box["height"]]
            elif "left" in box:
                parts = [box["left"], box["top"], box["right"], box["bottom"]]
            else:
                parts = [box["x1"], box["y1"], box["x2"], box["y2"]]
        else:
            parts = [float(number) for number in value]
    except (KeyError, TypeError, ValueError):
        return None
    return parts if len(parts) == 4 and all(map(math.isfinite, parts)) else None


def _to_percent_coordinates(raw: list[float]) -> list[float] | None:
    lower = min(raw)
    upper = max(raw)

    if lower >= -0.05 and upper <= 1.05:
        return [part * 100 for part in raw]

    if lower >= -2 and upper <= 102:
        return raw

    if lower >= -20 and upper <= 1020:
        return [part / 10 for part in raw]

    return None


def _dedupe_symbols(symbols: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop a detection when a better one of the same type covers the same place."""
    kept: list[dict[str, Any]] = []
    for symbol in sorted(symbols, key=_symbol_quality, reverse=True):
        for other in kept:
            if symbol["symbol_type"] != other["symbol_type"]:
                continue
            same_label = symbol["label"].casefold() == other["label"].casefold()
            if iou(symbol["bbox"], other["bbox"]) > (0.7 if same_label else 0.92):
                break
        else:
            kept.append(symbol)
    return sorted(kept, key=lambda item: (item["bbox"][1], item["bbox"][0], -item["confidence"]))


def _symbol_quality(symbol: dict[str, Any]) -> float:
    score = symbol["confidence"]
    label = symbol["label"].casefold()
    symbol_type = symbol["symbol_type"]
    if label:
        score += 0.06
    if symbol.get("bbox_source") == "vlm+geometry":
        score += 0.04
    if symbol_type == "motor" and label in {"m", "motor"}:
        score += 0.15
    if symbol_type == "flow_meter" and not label:
        score -= 0.04
    return score


def _refine_symbols_with_image(image: Image.Image, symbols: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not symbols:
        return []

    candidates = _shape_candidates(image)

    refined: list[dict[str, Any]] = []
    for symbol in symbols:
        if symbol["symbol_type"] not in REFINABLE_SYMBOL_TYPES:
            refined.append(symbol)
            continue

        candidate = _best_shape_candidate(symbol, candidates, image.size)
        if candidate is None:
            refined.append(symbol)
            continue

        updated = dict(symbol)
        updated["bbox"] = _pixel_bbox_to_percent(candidate.bbox, image.size)
        updated["bbox_source"] = "vlm+geometry"
        refined.append(updated)

    return _dedupe_symbols(refined)


def _shape_candidates(image: Image.Image) -> list[ShapeCandidate]:
    gray = np.array(image.convert("L"))
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)

    candidates: list[ShapeCandidate] = []
    contours, _ = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    image_area = image.size[0] * image.size[1]
    for contour in contours:
        x, y, width, height = cv2.boundingRect(contour)
        if width < 8 or height < 8:
            continue
        area = float(cv2.contourArea(contour))
        if area < 35:
            continue
        bbox_area = float(width * height)
        if bbox_area > image_area * 0.35:
            continue
        aspect = width / height
        fill = area / bbox_area if bbox_area else 0.0
        candidates.append(
            ShapeCandidate(
                bbox=(float(x), float(y), float(x + width), float(y + height)),
                kind="contour",
                area=area,
                aspect=aspect,
                fill=fill,
                horizontal_density=_line_density(binary, (x, y, x + width, y + height), "horizontal"),
                vertical_density=_line_density(binary, (x, y, x + width, y + height), "vertical"),
            )
        )

    circles = cv2.HoughCircles(
        cv2.medianBlur(gray, 5),
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=24,
        param1=80,
        param2=20,
        minRadius=8,
        maxRadius=max(10, min(image.size) // 5),
    )
    if circles is not None:
        for center_x, center_y, radius in np.round(circles[0, :]).astype(int):
            x1 = float(center_x - radius)
            y1 = float(center_y - radius)
            x2 = float(center_x + radius)
            y2 = float(center_y + radius)
            if x2 <= 0 or y2 <= 0 or x1 >= image.size[0] or y1 >= image.size[1]:
                continue
            area = math.pi * float(radius * radius)
            candidates.append(
                ShapeCandidate(
                    bbox := (
                        max(0.0, x1),
                        max(0.0, y1),
                        min(float(image.size[0]), x2),
                        min(float(image.size[1]), y2),
                    ),
                    kind="circle",
                    area=area,
                    aspect=1.0,
                    fill=math.pi / 4,
                    radius=float(radius),
                    horizontal_density=_line_density(binary, bbox, "horizontal"),
                    vertical_density=_line_density(binary, bbox, "vertical"),
                )
            )

    return candidates


def _line_density(
    binary: Any,
    bbox: tuple[float, float, float, float],
    orientation: str,
) -> float:
    x1, y1, x2, y2 = [int(round(value)) for value in bbox]
    height, width = binary.shape[:2]
    x1, x2 = max(0, x1), min(width, x2)
    y1, y2 = max(0, y1), min(height, y2)
    if x2 <= x1 or y2 <= y1:
        return 0.0

    if orientation == "horizontal":
        y = max(y1, min(y2 - 1, (y1 + y2) // 2))
        return float(np.count_nonzero(binary[y, x1:x2]) / max(1, x2 - x1))

    x = max(x1, min(x2 - 1, (x1 + x2) // 2))
    return float(np.count_nonzero(binary[y1:y2, x]) / max(1, y2 - y1))


def _best_shape_candidate(
    symbol: dict[str, Any],
    candidates: list[ShapeCandidate],
    image_size: tuple[int, int],
) -> ShapeCandidate | None:
    rough = _percent_bbox_to_pixels(symbol["bbox"], image_size)
    search = _search_bbox(symbol["symbol_type"], rough, image_size)
    best: tuple[float, ShapeCandidate] | None = None

    for candidate in candidates:
        if _bbox_area(candidate.bbox) < 20:
            continue
        if not _candidate_near_search(candidate.bbox, search):
            continue

        type_score = _candidate_type_score(symbol["symbol_type"], candidate)
        if type_score <= 0:
            continue

        center_score = _center_score(candidate.bbox, rough, search)
        overlap_score = _overlap_score(candidate.bbox, rough, search)
        size_score = _size_score(symbol["symbol_type"], candidate)
        score = type_score + center_score + overlap_score + size_score

        if best is None or score > best[0]:
            best = (score, candidate)

    if best is None or best[0] < 1.75:
        return None
    return best[1]


def _candidate_type_score(symbol_type: str, candidate: ShapeCandidate) -> float:
    aspect = candidate.aspect
    fill = candidate.fill
    width = candidate.bbox[2] - candidate.bbox[0]
    height = candidate.bbox[3] - candidate.bbox[1]

    if symbol_type == "motor":
        if max(width, height) > 130:
            return 0.0
        if 0.7 <= aspect <= 1.45 and fill >= 0.35 and width >= 20 and height >= 20:
            return 3.1 if candidate.kind == "contour" and fill >= 0.55 else 2.2
        if candidate.kind == "circle" and candidate.radius >= 12:
            return 2.4
        return 0.0

    if symbol_type in {"pressure_indicator", "temperature_indicator", "level_indicator", "flow_meter"}:
        if candidate.kind == "circle" and candidate.radius >= 12:
            return 1.5
        if 0.75 <= aspect <= 4.5 and fill >= 0.35 and width >= 18 and height >= 14:
            return 2.8 if candidate.kind == "contour" else 2.1
        return 0.0

    if symbol_type in {"centrifugal_pump", "positive_displacement_pump"}:
        if candidate.kind == "circle" and 16 <= candidate.radius <= 45:
            return 3.0 + min(1.6, candidate.horizontal_density * 1.6)
        if 0.7 <= aspect <= 1.6 and fill >= 0.3 and width >= 24 and height >= 20:
            return 1.8 + min(1.2, candidate.horizontal_density * 1.2)
        return 0.0

    if symbol_type == "vessel_tank":
        if candidate.kind != "contour":
            return 0.0
        if 0.25 <= aspect <= 0.85 and fill >= 0.45 and height >= 60:
            return 2.8
        return 0.0

    return 0.0


def _search_bbox(
    symbol_type: str,
    bbox: list[float],
    image_size: tuple[int, int],
) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = bbox
    width = max(1.0, x2 - x1)
    height = max(1.0, y2 - y1)
    left_factor = right_factor = 1.25
    top_factor = bottom_factor = 1.25

    if symbol_type in {"centrifugal_pump", "positive_displacement_pump"}:
        top_factor = 0.9
        bottom_factor = 2.25
    elif symbol_type in {"motor", "pressure_indicator", "temperature_indicator", "level_indicator", "flow_meter"}:
        top_factor = 1.7
        bottom_factor = 1.2
    elif symbol_type == "vessel_tank":
        left_factor = right_factor = 0.9
        top_factor = bottom_factor = 0.5

    return (
        max(0.0, x1 - width * left_factor),
        max(0.0, y1 - height * top_factor),
        min(float(image_size[0]), x2 + width * right_factor),
        min(float(image_size[1]), y2 + height * bottom_factor),
    )


def _candidate_near_search(
    candidate_bbox: tuple[float, float, float, float],
    search_bbox: tuple[float, float, float, float],
) -> bool:
    if _bbox_intersection_area(candidate_bbox, search_bbox) > 0:
        return True
    cx, cy = _bbox_center(candidate_bbox)
    sx1, sy1, sx2, sy2 = search_bbox
    return sx1 <= cx <= sx2 and sy1 <= cy <= sy2


def _center_score(
    candidate_bbox: tuple[float, float, float, float],
    rough_bbox: list[float],
    search_bbox: tuple[float, float, float, float],
) -> float:
    cx, cy = _bbox_center(candidate_bbox)
    rx, ry = _bbox_center(tuple(rough_bbox))
    search_width = max(1.0, search_bbox[2] - search_bbox[0])
    search_height = max(1.0, search_bbox[3] - search_bbox[1])
    normalized_distance = math.hypot((cx - rx) / search_width, (cy - ry) / search_height)
    return max(0.0, 1.0 - min(1.0, normalized_distance))


def _overlap_score(
    candidate_bbox: tuple[float, float, float, float],
    rough_bbox: list[float],
    search_bbox: tuple[float, float, float, float],
) -> float:
    rough_overlap = _bbox_intersection_area(candidate_bbox, tuple(rough_bbox)) / max(1.0, _bbox_area(candidate_bbox))
    search_overlap = _bbox_intersection_area(candidate_bbox, search_bbox) / max(1.0, _bbox_area(candidate_bbox))
    return min(1.0, rough_overlap + 0.35 * search_overlap)


def _size_score(symbol_type: str, candidate: ShapeCandidate) -> float:
    width = candidate.bbox[2] - candidate.bbox[0]
    height = candidate.bbox[3] - candidate.bbox[1]
    if symbol_type in {"centrifugal_pump", "positive_displacement_pump"}:
        return min(0.8, max(width, height) / 70)
    if symbol_type == "vessel_tank":
        return min(0.8, height / 180)
    if symbol_type == "motor":
        return min(0.6, min(width, height) / 80)
    return min(0.6, min(width, height) / 60)


def _bbox_center(bbox: tuple[float, float, float, float]) -> tuple[float, float]:
    return ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)


def _bbox_area(bbox: tuple[float, float, float, float]) -> float:
    return max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])


def _bbox_intersection_area(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _clamp(value: float) -> float:
    return max(0.0, min(100.0, value))


def _image_stddev(image: Image.Image) -> float:
    stat = ImageStat.Stat(image.convert("L"))
    return float(stat.stddev[0])


def _percent_bbox_to_pixels(bbox: list[float], image_size: tuple[int, int]) -> list[float]:
    width, height = image_size
    x1, y1, x2, y2 = bbox
    return [x1 / 100 * width, y1 / 100 * height, x2 / 100 * width, y2 / 100 * height]


def _pixel_bbox_to_percent(bbox: tuple[float, float, float, float], image_size: tuple[int, int]) -> list[float]:
    width, height = image_size
    x1, y1, x2, y2 = bbox
    return [
        round(_clamp(x1 / width * 100), 3),
        round(_clamp(y1 / height * 100), 3),
        round(_clamp(x2 / width * 100), 3),
        round(_clamp(y2 / height * 100), 3),
    ]
