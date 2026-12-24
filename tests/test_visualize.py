from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src.visualize import draw_detections, draw_graph


class VisualizeTests(unittest.TestCase):
    def test_pictures_are_saved(self) -> None:
        detections = [{"symbol_type": "motor", "label": "M", "bbox_absolute": [20, 20, 80, 70], "confidence": 0.9}]
        graph = {
            "nodes": [
                {"id": "0", "symbol_type": "motor", "label": "M", "bbox": [20, 20, 80, 70]},
                {"id": "1", "symbol_type": "gate_valve", "label": "", "bbox": [90, 20, 99, 70]},
            ],
            "edges": [{"source": "0", "target": "1", "connection_type": "pipe"}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "new"
            draw_detections(Image.new("RGB", (120, 100), "white"), detections, folder / "detections.png")
            draw_graph(graph, folder / "graph.png")
            draw_graph({"nodes": [], "edges": []}, folder / "empty.png")
            for path in folder.iterdir():
                with Image.open(path) as picture:
                    self.assertGreater(len(picture.convert("RGB").getcolors(1 << 24)), 1, path.name)
            self.assertEqual(len(list(folder.iterdir())), 3)


if __name__ == "__main__":
    unittest.main()
