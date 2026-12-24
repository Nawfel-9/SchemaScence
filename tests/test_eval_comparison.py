from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import eval as evaluation
from src import api_server

ITEM = {"id": "q01", "diagram": "1.png", "type": "counting", "question": "How many valves?", "answer": "3"}
PIPELINE = {
    "answer": "3",
    "graph_answer": {"answer": "2"},
    "visual_answer": {"answer": "3", "elapsed_seconds": 1.0},
    "hybrid_decision": {"final_answer_source": "visual_fallback"},
    "timing": {"total_seconds": 9.0, "visual_fallback_seconds": 1.0},
}
BASELINE = {"answer": "4", "elapsed_seconds": 0.9}


class EvalComparisonTests(unittest.TestCase):
    def test_baseline_is_a_separate_call(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            questions = root / "questions.json"
            questions.write_text(json.dumps([ITEM]), encoding="utf-8")
            with (
                patch.object(evaluation, "QUESTIONS_PATH", questions),
                patch.object(evaluation, "OUTPUTS_DIR", root),
                patch.object(evaluation, "EVAL_OUTPUTS_DIR", root / "eval"),
                patch.object(evaluation, "PARTIAL_PATH", root / "eval" / "partial.json"),
                patch.object(evaluation, "RESULTS_PATH", root / "eval" / "results.json"),
                patch.object(evaluation, "TABLE_PATH", root / "table.md"),
                patch.object(evaluation, "schemasense", return_value=PIPELINE),
                patch.object(evaluation, "baseline_answer", return_value=BASELINE) as baseline,
            ):
                rows = evaluation.run_eval()
            table = (root / "table.md").read_text(encoding="utf-8")

        baseline.assert_called_once()
        self.assertEqual(
            [rows[0][key] for key in ("ss_correct", "graph_correct", "bl_correct")], [True, False, False]
        )
        self.assertEqual(rows[0]["graph_seconds"], 8.0)
        self.assertIn("Graph-only accuracy: 0/1", table)
        header, divider, first = table.splitlines()[:3]
        self.assertEqual(header.count("|"), divider.count("|"))
        self.assertEqual(header.count("|"), first.count("|"))

    def test_web_comparison_uses_a_separate_baseline_call(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (
                patch.object(api_server, "read_questions", return_value=[ITEM]),
                patch.object(api_server, "_write_eval_artifacts", return_value={}),
                patch("src.orchestrator.schemasense", return_value=PIPELINE),
                patch("src.baseline.baseline_answer", return_value=BASELINE) as baseline,
            ):
                api_server.EVAL_STOP_EVENT.clear()
                api_server._run_eval_comparison()
            snapshot = api_server._eval_snapshot()
        baseline.assert_called_once()
        self.assertFalse(snapshot.get("error"), snapshot.get("error"))
        self.assertEqual(snapshot["summary"]["schemasense_correct"], 1)
        self.assertEqual(snapshot["summary"]["graph_correct"], 0)
        self.assertEqual(snapshot["summary"]["baseline_correct"], 0)


if __name__ == "__main__":
    unittest.main()
