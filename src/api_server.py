"""Web page and its API, at http://127.0.0.1:7860.

    python src/api_server.py
"""

from __future__ import annotations

import hashlib
import json
import logging
import sys
import threading
import time
from pathlib import Path
from typing import Any

import requests
import uvicorn
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

if __package__ in {None, ""}:  # started as python src/api_server.py
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import eval as evaluation
from src.baseline import baseline_answer
from src.common import CACHE_DIR, DIAGRAMS_DIR, OUTPUTS_DIR, ROOT
from src.orchestrator import schemasense
from src.visualize import draw_detections, draw_graph
from src.vlm import BASE_URL, VLM_MODEL

WEB_DIR = ROOT / "web"
UPLOADS_DIR = CACHE_DIR / "uploads"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
DEFAULT_QUESTION = "Describe this engineering diagram in one sentence."

OUTPUTS_DIR.mkdir(exist_ok=True)  # not in the repository, so missing on a fresh clone
app = FastAPI(title="SchemaSense")
app.mount("/web", StaticFiles(directory=WEB_DIR), name="web")
app.mount("/outputs", StaticFiles(directory=OUTPUTS_DIR), name="outputs")
app.mount("/diagrams", StaticFiles(directory=DIAGRAMS_DIR), name="diagrams")


@app.exception_handler(ValueError)  # bad request, or useless answer from the model
@app.exception_handler(RuntimeError)  # model offline
@app.exception_handler(Exception)  # anything else is also printed by the server
def show_error(request: Request, exc: Exception) -> JSONResponse:
    """Errors are shown in the page."""
    return JSONResponse({"ok": False, "error": str(exc)}, status_code=500)


@app.get("/")
def page() -> FileResponse:
    return FileResponse(WEB_DIR / "demo" / "index.html")


@app.get("/api/state")
def state() -> dict[str, Any]:
    """Everything the page needs when it opens."""
    diagrams = sorted(
        (path for path in DIAGRAMS_DIR.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS),
        key=lambda path: (not path.stem.isdigit(), path.stem.zfill(8)),
    )
    return {
        "ok": True,
        "diagrams": [{"name": path.name, "url": f"/diagrams/{path.name}"} for path in diagrams],
        "questions": evaluation.load_questions(),
        **model_status(),
    }


def model_status() -> dict[str, Any]:
    try:
        response = requests.get(f"{BASE_URL}/models", timeout=2)
        response.raise_for_status()
        names = [item["id"] for item in response.json()["data"]]
    except (requests.RequestException, ValueError, KeyError):
        return {"model_online": False, "active_model": VLM_MODEL, "server_url": BASE_URL}
    return {"model_online": True, "active_model": names[0] if names else VLM_MODEL, "server_url": BASE_URL}


def require_model() -> dict[str, Any]:
    status = model_status()
    if not status["model_online"]:
        raise RuntimeError("The model is offline. Start llama-server, then try again.")
    return status


# ----- One question -----

current_step = ""


def set_step(step: str) -> None:
    global current_step
    current_step = step


@app.get("/api/analyze/step")
def analysis_step() -> dict[str, Any]:
    return {"ok": True, "step": current_step}


# This function is not async on purpose: FastAPI then runs it in a thread, and the
# page keeps working during an analysis.
@app.post("/api/analyze")
def analyze(
    question: str = Form(""),
    sample_name: str = Form(""),
    compare_baseline: bool = Form(False),
    diagram: UploadFile | None = File(None),
) -> dict[str, Any]:
    status = require_model()
    question = question.strip() or DEFAULT_QUESTION
    path = save_upload(diagram.file.read(), diagram.filename or "") if diagram else sample_path(sample_name)
    try:
        result = schemasense(path, question, on_step=set_step)
    finally:
        set_step("")

    with Image.open(path) as opened:
        image = opened.copy()
    spotting, graph = OUTPUTS_DIR / "spotting" / f"{path.stem}.png", OUTPUTS_DIR / "graphs" / f"{path.stem}.png"
    draw_detections(image, result["detections"], spotting)
    draw_graph(result["graph"], graph)

    result = {
        "ok": True,
        **status,
        **result,
        "baseline": baseline_answer(image, question) if compare_baseline else None,
        "outputs": {"spotting_image": output_url(spotting), "graph_image": output_url(graph)},
    }
    latest = OUTPUTS_DIR / "analysis" / "latest_analysis.json"
    latest.parent.mkdir(exist_ok=True)
    latest.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def sample_path(name: str) -> Path:
    path = DIAGRAMS_DIR / Path(name).name  # the name alone, so that no other folder can be read
    if not path.is_file():
        raise ValueError("Select a sample diagram or upload one.")
    return path


def save_upload(content: bytes, name: str) -> Path:
    suffix = Path(name).suffix.lower()
    if suffix not in IMAGE_EXTENSIONS:
        raise ValueError("The file must be a PNG, JPG, WEBP, BMP or TIFF image.")
    if not 0 < len(content) <= MAX_UPLOAD_BYTES:
        raise ValueError("The file is empty or larger than 20 MB.")
    path = UPLOADS_DIR / f"{hashlib.md5(content).hexdigest()}{suffix}"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def output_url(path: Path) -> str:
    return "/" + path.relative_to(ROOT).as_posix()


# ----- Complete comparison -----


class Comparison:
    """Runs eval.py in the background, and keeps what the page shows about it."""

    def __init__(self) -> None:
        self.thread: threading.Thread | None = None
        self.stop = threading.Event()
        self.started = 0.0
        self.state: dict[str, Any] = {"status": "idle"}

    def running(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def start(self) -> None:
        if self.running():
            return
        questions = evaluation.load_questions()
        self.stop.clear()
        self.started = time.time()
        self.state = {"status": "running", "total": len(questions)}
        self.thread = threading.Thread(target=self.run, args=(questions,), daemon=True)
        self.thread.start()

    def run(self, questions: list[dict]) -> None:
        try:
            evaluation.run_eval(questions, self.show_step, self.show_rows, self.stop.is_set)
            status = {"status": "stopped" if self.stop.is_set() else "completed"}
        except Exception as exc:
            logging.exception("The comparison failed")
            status = {"status": "error", "error": str(exc)}
        self.state = {**self.state, **status, "elapsed_seconds": self.elapsed(), "current": None}

    def show_step(self, item: dict, step: str) -> None:
        current = {"id": item["id"], "diagram": item["diagram"], "question": item["question"], "step": step}
        self.state = {**self.state, "current": current}

    def show_rows(self, rows: list[dict]) -> None:
        outputs = {"table": output_url(evaluation.TABLE_PATH), "results": output_url(evaluation.RESULTS_PATH)}
        self.state = {**self.state, "rows": rows[-8:], "summary": evaluation.summarize(rows), "outputs": outputs}

    def elapsed(self) -> float:
        return round(time.time() - self.started, 1)

    def snapshot(self) -> dict[str, Any]:
        state = self.state  # replaced as a whole at each change, never modified
        if not self.running():
            return state
        return {**state, "status": "stopping" if self.stop.is_set() else "running", "elapsed_seconds": self.elapsed()}


comparison = Comparison()


@app.post("/api/eval/start")
def start_comparison() -> dict[str, Any]:
    require_model()
    comparison.start()
    return {"ok": True, "eval": comparison.snapshot()}


@app.post("/api/eval/stop")
def stop_comparison() -> dict[str, Any]:
    """The comparison stops after the current question."""
    comparison.stop.set()
    return {"ok": True, "eval": comparison.snapshot()}


@app.get("/api/eval/status")
def comparison_status() -> dict[str, Any]:
    return {"ok": True, "eval": comparison.snapshot()}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=7860)
