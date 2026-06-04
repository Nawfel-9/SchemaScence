"""IoU-matched symbol-detection precision / recall / F1 against manual ground truth.

The repository ships no symbol-level ground truth, so this metric *cannot* be
computed from the workspace as-is. This script is the reproducible path to that
metric: it defines the annotation schema, validates an annotation file, and scores
the system's cached detections against it.

Ground-truth schema (one JSON file per diagram under experiments/annotations/):

    {
      "diagram": "9.png",
      "image_size": {"width": 794, "height": 357},
      "boxes": [
        {"symbol_type": "globe_valve",        "bbox_absolute": [x1, y1, x2, y2]},
        {"symbol_type": "vessel_tank",         "bbox_absolute": [x1, y1, x2, y2]},
        {"symbol_type": "pressure_indicator",  "bbox_absolute": [x1, y1, x2, y2]}
      ]
    }

bbox_absolute is in pixels, top-left origin, x1<x2, y1<y2 (the same convention the
connector uses for graph node boxes). symbol_type must come from the spotter's
canonical vocabulary (src/agents/spotter.py: SYMBOL_TYPES / SYMBOL_ALIASES).

Annotation protocol (to keep the metric defensible):
  1. Two annotators independently box every canonical symbol body (not its label
     text or connecting lines), following the spotter prompt's boxing rules.
  2. Reconcile disagreements; report inter-annotator IoU agreement.
  3. A prediction is a true positive if it has IoU >= --iou (default 0.5) with an
     unmatched GT box *of the same symbol_type*; greedy matching by descending IoU.
  4. precision = TP / (TP + FP), recall = TP / (TP + FN), F1 = harmonic mean.

Usage:
    conda run -n SS python experiments/detection_eval.py            # scores any annotated diagrams
    conda run -n SS python experiments/detection_eval.py --iou 0.5
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DIAGRAMS = ROOT / "data" / "diagrams"
CACHE = ROOT / "data" / "cache"
ANNOT = ROOT / "experiments" / "annotations"
OUT = ROOT / "paper" / "tables" / "detection_metrics.md"


def md5_file(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def iou(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union else 0.0


def load_cached_detections(diagram: str) -> list[dict[str, Any]] | None:
    path = DIAGRAMS / diagram
    if not path.exists():
        return None
    det_path = CACHE / f"{md5_file(path)}_detections.json"
    if not det_path.exists():
        return None
    return json.loads(det_path.read_text(encoding="utf-8"))


def to_absolute(det: dict[str, Any], width: int, height: int) -> list[float] | None:
    if "bbox_absolute" in det and len(det["bbox_absolute"]) == 4:
        return [float(v) for v in det["bbox_absolute"]]
    bbox = det.get("bbox") or det.get("bbox_percent")
    if not bbox or len(bbox) != 4:
        return None
    x1, y1, x2, y2 = (float(v) for v in bbox)
    if all(0 <= v <= 100 for v in (x1, y1, x2, y2)):  # percent
        return [x1 / 100 * width, y1 / 100 * height, x2 / 100 * width, y2 / 100 * height]
    return [x1, y1, x2, y2]


def score(diagram: str, gt: dict[str, Any], iou_threshold: float) -> dict[str, Any] | None:
    dets = load_cached_detections(diagram)
    if dets is None:
        return None
    width = gt["image_size"]["width"]
    height = gt["image_size"]["height"]
    preds = []
    for d in dets:
        box = to_absolute(d, width, height)
        if box is not None:
            preds.append((str(d.get("symbol_type", "?")), box, float(d.get("confidence", 0.0))))
    gts = [(str(b["symbol_type"]), [float(v) for v in b["bbox_absolute"]]) for b in gt["boxes"]]

    matched_gt: set[int] = set()
    tp = 0
    pairs = []
    for ptype, pbox, _ in sorted(preds, key=lambda x: -x[2]):
        best_j, best_iou = -1, 0.0
        for j, (gtype, gbox) in enumerate(gts):
            if j in matched_gt or gtype != ptype:
                continue
            v = iou(pbox, gbox)
            if v > best_iou:
                best_iou, best_j = v, j
        if best_j >= 0 and best_iou >= iou_threshold:
            matched_gt.add(best_j)
            tp += 1
            pairs.append((ptype, round(best_iou, 3)))
    fp = len(preds) - tp
    fn = len(gts) - tp
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "diagram": diagram,
        "n_pred": len(preds),
        "n_gt": len(gts),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score detections against manual GT.")
    parser.add_argument("--iou", type=float, default=0.5)
    args = parser.parse_args()

    ANNOT.mkdir(parents=True, exist_ok=True)
    annotation_files = sorted(ANNOT.glob("*.json"))
    if not annotation_files:
        print(
            "No ground-truth annotation files found in experiments/annotations/.\n"
            "Symbol-level ground truth is NOT present in the repository, so detection\n"
            "precision/recall/F1 cannot be computed yet. Create annotation files using\n"
            "the schema documented at the top of this script, then re-run.\n"
        )
        return

    rows = []
    for f in annotation_files:
        gt = json.loads(f.read_text(encoding="utf-8"))
        result = score(gt["diagram"], gt, args.iou)
        if result:
            rows.append(result)
            print(result)

    if rows:
        tp = sum(r["tp"] for r in rows)
        fp = sum(r["fp"] for r in rows)
        fn = sum(r["fn"] for r in rows)
        micro_p = tp / (tp + fp) if (tp + fp) else 0.0
        micro_r = tp / (tp + fn) if (tp + fn) else 0.0
        micro_f1 = 2 * micro_p * micro_r / (micro_p + micro_r) if (micro_p + micro_r) else 0.0
        lines = [f"# Symbol-detection metrics (IoU >= {args.iou})", ""]
        lines.append("| Diagram | Pred | GT | TP | FP | FN | P | R | F1 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in rows:
            lines.append(
                f"| {r['diagram']} | {r['n_pred']} | {r['n_gt']} | {r['tp']} | {r['fp']} | {r['fn']} "
                f"| {r['precision']} | {r['recall']} | {r['f1']} |"
            )
        lines.append("")
        lines.append(
            f"Micro-averaged over {len(rows)} annotated diagrams: "
            f"P={micro_p:.3f}, R={micro_r:.3f}, F1={micro_f1:.3f} "
            f"(TP={tp}, FP={fp}, FN={fn})."
        )
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
