"""Requests to the local vision-language model, served by llama.cpp."""

from __future__ import annotations

import base64
import json
import os
from io import BytesIO

from dotenv import load_dotenv
from openai import APIConnectionError, OpenAI
from PIL import Image

load_dotenv()

BASE_URL = os.getenv("LLAMA_CPP_BASE_URL", "http://127.0.0.1:8080/v1").rstrip("/")
API_KEY = os.getenv("LLAMA_CPP_API_KEY", "local-no-key")
VLM_MODEL = os.getenv("VLM_MODEL", "local-vlm")
VLM_TIMEOUT_SECONDS = float(os.getenv("VLM_TIMEOUT_SECONDS", "75"))

JSON_ONLY = (
    "\n\nIMPORTANT: Return ONLY valid JSON. No preamble, no markdown "
    "code fences, no explanation. Start your response with { or ["
)

_client: OpenAI | None = None
# Every request goes through ask_vlm(), so the experiments can count them here.
_call_count = 0


def reset_call_count() -> None:
    global _call_count
    _call_count = 0


def get_call_count() -> int:
    """Number of requests since the last reset."""
    return _call_count


def _image_to_data_uri(image: Image.Image) -> str:
    if image.mode in {"RGBA", "LA"} or (image.mode == "P" and "transparency" in image.info):
        # Put transparent drawings on white, otherwise their background turns black.
        rgba = image.convert("RGBA")
        white = Image.new("RGBA", rgba.size, "white")
        white.alpha_composite(rgba)
        image = white.convert("RGB")
    elif image.mode not in {"RGB", "L"}:
        image = image.convert("RGB")

    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def ask_vlm(
    prompt: str,
    image: Image.Image | None = None,
    temperature: float = 0.0,
    max_tokens: int = 2048,
) -> str:
    """Send one prompt, with or without an image, and return the text of the answer."""
    global _client, _call_count
    _call_count += 1
    if _client is None:
        _client = OpenAI(base_url=BASE_URL, api_key=API_KEY, timeout=VLM_TIMEOUT_SECONDS)

    content = [{"type": "text", "text": prompt}]
    if image is not None:
        content.append({"type": "image_url", "image_url": {"url": _image_to_data_uri(image)}})
    try:
        response = _client.chat.completions.create(
            model=VLM_MODEL,
            messages=[{"role": "user", "content": content}],
            temperature=temperature,
            max_tokens=max_tokens,
        )
    except APIConnectionError as exc:
        raise RuntimeError(f"No model answers at {BASE_URL}. Start llama-server as shown in README.md.") from exc
    return response.choices[0].message.content or ""


def _strip_markdown_fences(text: str) -> str:
    stripped = text.strip()
    if not stripped.startswith("```"):
        return stripped

    lines = stripped.splitlines()[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def _parse_json_response(text: str) -> dict | list:
    stripped = _strip_markdown_fences(text)
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        for index, character in enumerate(stripped):
            if character not in "[{":
                continue
            try:
                parsed, _ = decoder.raw_decode(stripped[index:])
            except json.JSONDecodeError:
                continue
            break
        else:
            raise

    if isinstance(parsed, (dict, list)):
        return parsed
    raise ValueError("VLM returned valid JSON, but it was not a dict or list.")


def _retry_prompt(original_prompt: str, last_response: str, attempt: int) -> str:
    excerpt = (last_response or "").strip()[:160]
    if attempt <= 1:
        return (
            original_prompt
            + "\n\nYour previous response was not valid JSON. Try again. "
            "Return ONLY JSON. No prose, no markdown fences, no explanation."
        )
    return (
        original_prompt
        + "\n\nLast response (truncated) that could not be parsed as JSON:\n"
        + excerpt
        + "\n\nReturn ONLY a JSON object or array. If you cannot answer, "
        "return an empty JSON object {} with no other text."
    )


def ask_vlm_json(
    prompt: str,
    image: Image.Image | None = None,
    retries: int = 2,
    max_tokens: int = 2048,
) -> dict | list:
    """Like ask_vlm(), but returns parsed JSON and asks again when the answer is not valid."""
    current_prompt = prompt
    for attempt in range(retries + 1):
        text = ask_vlm(current_prompt + JSON_ONLY, image=image, max_tokens=max_tokens)
        try:
            return _parse_json_response(text)
        except json.JSONDecodeError as exc:
            error = exc
            current_prompt = _retry_prompt(prompt, text, attempt + 1)
    raise ValueError(f"The model did not return valid JSON after {retries + 1} attempts.") from error
