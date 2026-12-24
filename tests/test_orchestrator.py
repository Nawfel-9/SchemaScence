from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import networkx as nx
from PIL import Image

import src.orchestrator as orchestrator


class OrchestratorTests(unittest.TestCase):
    def test_schemasense_runs_and_reuses_md5_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            image_path = root / "diagram.png"
            Image.new("RGB", (120, 100), "white").save(image_path)
            cache_dir = root / "cache"

            graph = nx.Graph(warnings=[], queries={"attempted": 0, "failed": 0})
            graph.add_node(0, symbol_type="motor", label="M", bbox=[10, 10, 50, 50])
            detections = [{"symbol_type": "motor", "label": "M", "bbox_absolute": [10, 10, 50, 50], "confidence": 0.9}]
            answer = {
                "answer": "motor",
                "reasoning": "Graph contains one motor.",
                "confidence": 0.9,
                "used_image_lookup": False,
            }

            with (
                patch.object(orchestrator, "CACHE_DIR", cache_dir),
                patch.object(orchestrator, "spot_all_symbols", return_value=detections) as spotter,
                patch.object(orchestrator, "build_graph", return_value=graph) as connector,
                patch.object(orchestrator, "answer_question", return_value=answer),
            ):
                first = orchestrator.schemasense(str(image_path), "What is shown?", use_cache=True, use_hybrid=False)
                second = orchestrator.schemasense(str(image_path), "What is shown?", use_cache=True, use_hybrid=False)

            self.assertFalse(first["cache_hit"])
            self.assertTrue(second["cache_hit"])
            self.assertEqual(second["timing"]["spotting_seconds"], 0)
            self.assertEqual(second["timing"]["graph_seconds"], 0)
            self.assertEqual(second["answer"], "motor")
            self.assertEqual(second["graph_stats"], {"nodes": 1, "edges": 0})
            spotter.assert_called_once()
            connector.assert_called_once()

    def test_whole_picture_wins_unless_it_finds_nothing(self) -> None:
        graph = nx.Graph(warnings=[], queries={"attempted": 0, "failed": 0})
        from_graph = {"answer": "graph answer", "reasoning": "", "confidence": 0.9, "used_image_lookup": False}
        for visual, expected in (("visual answer", "visual answer"), ("Unknown", "graph answer"), ("", "graph answer")):
            steps = []
            with (
                tempfile.TemporaryDirectory() as tmpdir,
                patch.object(orchestrator, "CACHE_DIR", Path(tmpdir)),
                patch.object(orchestrator, "spot_all_symbols", return_value=[]),
                patch.object(orchestrator, "build_graph", return_value=graph),
                patch.object(orchestrator, "answer_question", return_value=from_graph),
                patch.object(
                    orchestrator,
                    "baseline_answer",
                    return_value={"answer": visual, "confidence": 0.67, "elapsed_seconds": 0.1},
                ),
            ):
                image_path = Path(tmpdir) / "diagram.png"
                Image.new("RGB", (20, 20), "white").save(image_path)
                result = orchestrator.schemasense(image_path, "What is shown?", on_step=steps.append)
            self.assertEqual(result["answer"], expected)
            self.assertEqual(result["answer_source"], "visual_fallback" if expected == visual else "graph")
            self.assertEqual(result["visual_answer"]["answer"], visual)
            self.assertEqual(steps, ["Spotter", "Connector", "Reasoner", "Answer"])


if __name__ == "__main__":
    unittest.main()
