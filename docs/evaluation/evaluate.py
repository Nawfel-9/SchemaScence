"""Summarise the stored evaluation for the figures of this site.

    python docs/evaluation/evaluate.py

Reads experiments/results/ablations.json and paper/tables/dataset_stats.json, so no
model is needed. To measure again, run experiments/run_ablations.py first.
"""

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    records = json.loads((ROOT / "experiments/results/ablations.json").read_text(encoding="utf-8"))["records"]
    diagrams = json.loads((ROOT / "paper/tables/dataset_stats.json").read_text(encoding="utf-8"))["per_diagram"]
    right = lambda rows, config: sum(r["configs"][config]["correct"] for r in rows)
    mean = lambda config, key: sum(r["configs"][config][key] for r in records) / len(records)

    types = {}
    for kind in Counter(r["type"] for r in records):
        rows = [r for r in records if r["type"] == kind]
        types[kind] = {"n": len(rows), "image": right(rows, "single_shot"), "graph": right(rows, "graph_only")}
    split = {}
    for name, test in (("with_graph", lambda n: n > 0), ("empty", lambda n: n == 0)):
        rows = [r for r in records if test(r["configs"]["graph_only"]["graph_nodes"])]
        split[name] = {"n": len(rows), "image": right(rows, "single_shot"), "graph": right(rows, "graph_only")}
    results = {
        "n": len(records), "types": types, "split": split,
        "totals": {c: right(records, c) for c in ("single_shot", "graph_only", "hybrid")},
        "seconds": {c: round(mean(c, "elapsed_seconds"), 2) for c in ("single_shot", "graph_only", "hybrid")},
        "calls": {c: round(mean(c, "vlm_calls"), 2) for c in ("single_shot", "graph_only", "hybrid")},
        "either": sum(r["configs"]["single_shot"]["correct"] or r["configs"]["graph_only"]["correct"] for r in records),
        "cached": all(r["configs"][c]["cache_hit"] for r in records for c in ("graph_only", "hybrid")),
        "diagrams": [[d["diagram"].split(".")[0], d["cached_graph_nodes"], d["cached_graph_edges"]] for d in diagrams],
    }
    print(json.dumps(results, indent=1))
    target = ROOT / "docs" / "src" / "data" / "results.json"
    target.write_text(json.dumps(results, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    main()
