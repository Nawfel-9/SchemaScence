"""Asks the model one question about the complete drawing, without any other step."""

from __future__ import annotations

import time

from PIL import Image

from src.common import confidence_of
from src.vlm import ask_vlm, ask_vlm_json

INSTRUCTIONS = (
    "You are an expert process engineer. Looking at this engineering "
    "diagram, answer this question precisely and briefly.\n"
)


def baseline_answer(image: Image.Image, question: str) -> dict:
    started = time.perf_counter()
    prompt = f"{INSTRUCTIONS}Question: {question}\n"
    answer, confidence = "", None
    try:
        result = ask_vlm_json(
            prompt
            + "Return JSON only with this shape:\n"
            + '{"answer": "short answer", "confidence": 0.0}\n'
            + "The confidence must be your self-rated certainty from 0.0 to 1.0.",
            image=image,
            retries=1,
            max_tokens=192,
        )
        if isinstance(result, dict):
            answer, confidence = str(result.get("answer", "")).strip(), result.get("confidence")
    except ValueError:
        pass  # not valid JSON: ask again for the answer alone
    if not answer:
        answer = ask_vlm(prompt + "Answer with just the answer, no explanation.", image=image, max_tokens=128).strip()
        confidence = None
    return {
        "answer": answer,
        "confidence": confidence_of(confidence, _default_confidence(answer)),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }


def _default_confidence(answer: str) -> float:
    """Used when the model gives no confidence of its own."""
    text = answer.lower()
    if text in {"", "unknown", "none", "n/a", "not visible"}:
        return 0.0
    if any(token in text for token in ("unclear", "cannot determine", "not sure", "appears")):
        return 0.45
    return 0.6
