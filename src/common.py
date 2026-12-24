"""Folders and small helpers shared by the whole project."""

from __future__ import annotations

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIAGRAMS_DIR = ROOT / "data" / "diagrams"
QUESTIONS_PATH = ROOT / "data" / "questions.json"
CACHE_DIR = ROOT / "data" / "cache"
OUTPUTS_DIR = ROOT / "outputs"


def resolve_image(path: str | Path) -> Path:
    """Accept a path relative to the project, and check that the file exists."""
    path = ROOT / path  # an absolute path stays as it is
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")
    return path


def file_md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def confidence_of(value: object, default: float = 0.0) -> float:
    """A confidence given by the model, brought between 0 and 1."""
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return default


def iou(a: list[float], b: list[float]) -> float:
    """Overlap of two boxes: shared area divided by total area."""
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    shared = width * height
    total = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - shared
    return shared / total if total else 0.0
