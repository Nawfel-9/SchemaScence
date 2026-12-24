from __future__ import annotations

import io
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

import eval as evaluation
from src import api_server

ITEM = {"id": "q01", "diagram": "1.png", "type": "counting", "question": "How many valves?", "answer": "3"}
PIPELINE = {
    "answer": "3",
    "answer_source": "visual_fallback",
    "graph_answer": {"answer": "2"},
    "timing": {"total_seconds": 9.0, "visual_fallback_seconds": 1.0},
    "detections": [],
    "graph": {"nodes": [], "edges": []},
}
BASELINE = {"answer": "4", "confidence": 0.5, "elapsed_seconds": 0.9}
ONLINE = {"model_online": True, "active_model": "test", "server_url": "http://test"}


class ComparisonTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory(dir=api_server.OUTPUTS_DIR)
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        for target, name, value in (
            (evaluation, "RESULTS_PATH", self.folder / "eval" / "results.json"),
            (evaluation, "TABLE_PATH", self.folder / "table.md"),
            (evaluation, "schemasense", lambda *args, **kwargs: PIPELINE),
            (api_server, "schemasense", lambda *args, **kwargs: PIPELINE),
            (api_server, "OUTPUTS_DIR", self.folder),
            (api_server, "UPLOADS_DIR", self.folder / "uploads"),
            (api_server, "model_status", lambda: ONLINE),
        ):
            patcher = patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.client = TestClient(api_server.app, raise_server_exceptions=False)

    def test_baseline_is_a_separate_call(self) -> None:
        with patch.object(evaluation, "baseline_answer", return_value=BASELINE) as baseline:
            rows = evaluation.run_eval([ITEM])
        table = evaluation.TABLE_PATH.read_text(encoding="utf-8")
        baseline.assert_called_once()
        self.assertEqual(
            [rows[0][key] for key in ("ss_correct", "graph_correct", "bl_correct")], [True, False, False]
        )
        self.assertEqual(rows[0]["graph_seconds"], 8.0)
        self.assertIn("Graph-only accuracy: 0/1", table)
        self.assertIn("| counting | 1/1 | 0/1 | 0/1 | 1 |", table)
        header, divider, first = table.splitlines()[:3]
        self.assertEqual(header.count("|"), divider.count("|"))
        self.assertEqual(header.count("|"), first.count("|"))

    def test_comparison_from_the_page_can_be_stopped(self) -> None:
        reached, go_on = threading.Event(), threading.Event()

        def slow_baseline(*args):
            reached.set()
            go_on.wait(5)
            return BASELINE

        with (
            patch.object(evaluation, "baseline_answer", slow_baseline),
            patch.object(evaluation, "load_questions", return_value=[ITEM, ITEM, ITEM]),
        ):
            self.assertEqual(self.client.post("/api/eval/start").json()["eval"]["status"], "running")
            reached.wait(5)
            running = self.client.get("/api/eval/status").json()["eval"]
            self.assertEqual(running["current"]["step"], "Baseline")
            self.assertEqual(self.client.post("/api/eval/stop").json()["eval"]["status"], "stopping")
            go_on.set()
            api_server.comparison.thread.join(5)
        done = self.client.get("/api/eval/status").json()["eval"]
        self.assertEqual((done["status"], done["total"], done["summary"]["completed"]), ("stopped", 3, 1))
        self.assertEqual(done["summary"]["schemasense_correct"], 1)

    def test_page_and_sample_question(self) -> None:
        self.assertIn("SchemaSense", self.client.get("/").text)
        state = self.client.get("/api/state").json()
        self.assertEqual([item["name"] for item in state["diagrams"]][:3], ["1.png", "2.png", "3.png"])
        self.assertEqual(self.client.get(state["diagrams"][0]["url"]).status_code, 200)
        result = self.client.post("/api/analyze", data={"question": "How many?", "sample_name": "1.png"}).json()
        self.assertEqual((result["ok"], result["answer"], result["baseline"]), (True, "3", None))
        self.assertTrue((self.folder / "graphs" / "1.png").exists())

    def test_uploads(self) -> None:
        buffer = io.BytesIO()
        Image.new("RGB", (50, 50), "white").save(buffer, "PNG")
        send = lambda name, content: self.client.post("/api/analyze", files={"diagram": (name, content)}).json()
        self.assertTrue(send("plan.png", buffer.getvalue())["ok"])
        self.assertIn("must be a PNG", send("notes.txt", b"text")["error"])
        self.assertIn("empty", send("plan.png", b"")["error"])

    def test_only_sample_diagrams_can_be_read(self) -> None:
        for name in ("", "../questions.json", "missing.png"):
            result = self.client.post("/api/analyze", data={"sample_name": name}).json()
            self.assertEqual(result, {"ok": False, "error": "Select a sample diagram or upload one."})


if __name__ == "__main__":
    unittest.main()
