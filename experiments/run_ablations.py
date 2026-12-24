"""Ablation / baseline harness for SchemaSense with *separated* configurations.

Motivation
----------
The original evaluator (eval.py) and web comparison reused SchemaSense's own
full-image visual answer as the "baseline" (see orchestrator._hybrid_answer; both
have since been changed to call the baseline separately). Because the hybrid selector almost always
returns that visual answer, their "SchemaSense" and "baseline" columns were
produced by the *same* VLM call and could not be compared. This harness instead runs
each configuration independently so the comparison is real.

Configurations
--------------
  single_shot   : baseline_answer(image, question)         -- one full-image VLM call.
                  This is identical, by construction, to the system's "visual
                  verifier": orchestrator._hybrid_answer calls baseline_answer for
                  the verifier. So single_shot == the visual-only verifier baseline.
  graph_only    : schemasense(..., use_hybrid=False)        -- final answer is the
                  graph-first reasoner's answer (the reasoner may still consult image
                  crops for matched nodes; it just has no full-image verifier).
  hybrid        : schemasense(..., use_hybrid=True)         -- the full shipped system,
                  which fuses graph reasoning with the full-image verifier.

For every (question, config) we record the predicted answer, correctness (reusing
eval.grade), the grading route (rule vs LLM judge), per-stage timing, the number of
VLM calls made by the pipeline (excluding grading), graph node/edge counts, whether
an image lookup was used, and -- for hybrid -- the recorded final-answer source.

Determinism: all pipeline calls use temperature 0 (greedy). Detection and graph
construction are read from data/cache/ (MD5-keyed), so they are identical across
configs within a run.

Usage
-----
    conda run -n SS python experiments/run_ablations.py                # all 45 Q, all configs
    conda run -n SS python experiments/run_ablations.py --limit 3      # smoke test
    conda run -n SS python experiments/run_ablations.py --configs single_shot graph_only

Outputs
-------
    experiments/results/ablations.json        per-question records + summary
    paper/tables/ablation_summary.md           human-readable summary tables
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval import grade
from src import vlm
from src.baseline import baseline_answer
from src.orchestrator import schemasense

QUESTIONS = ROOT / "data" / "questions.json"
DIAGRAMS = ROOT / "data" / "diagrams"
RESULTS_DIR = ROOT / "experiments" / "results"
OUT_JSON = RESULTS_DIR / "ablations.json"
OUT_MD = ROOT / "paper" / "tables" / "ablation_summary.md"

ALL_CONFIGS = ["single_shot", "graph_only", "hybrid"]


def run_config(config: str, image_path: str, question: str, qtype: str) -> dict[str, Any]:
    """Run one configuration on one question. Returns a metrics dict.

    vlm_calls counts only the pipeline's calls (the counter is read before grading).
    """
    vlm.reset_call_count()
    started = time.perf_counter()

    if config == "single_shot":
        out = baseline_answer(image_path, question)
        elapsed = round(time.perf_counter() - started, 3)
        return {
            "answer": str(out.get("answer", "")),
            "confidence": float(out.get("confidence", 0.0)),
            "elapsed_seconds": elapsed,
            "vlm_calls": vlm.get_call_count(),
            "graph_nodes": 0,
            "graph_edges": 0,
            "used_image_lookup": True,  # full image is always consulted
            "final_answer_source": "single_shot",
            "cache_hit": None,
        }

    use_hybrid = config == "hybrid"
    out = schemasense(image_path, question, use_cache=True, question_type=qtype, use_hybrid=use_hybrid)
    elapsed = round(time.perf_counter() - started, 3)
    decision = out.get("hybrid_decision", {}) if isinstance(out.get("hybrid_decision"), dict) else {}
    return {
        "answer": str(out.get("answer", "")),
        "confidence": float(out.get("confidence", 0.0)),
        "elapsed_seconds": elapsed,
        "vlm_calls": vlm.get_call_count(),
        "graph_nodes": int(out.get("graph_stats", {}).get("nodes", 0)),
        "graph_edges": int(out.get("graph_stats", {}).get("edges", 0)),
        "used_image_lookup": bool(out.get("used_image_lookup", False)),
        "final_answer_source": str(decision.get("final_answer_source", "graph")),
        "cache_hit": bool(out.get("cache_hit", False)),
        "n_detections": int(out.get("n_detections", 0)),
        "timing": out.get("timing", {}),
        "connector_queries": out.get("connector_queries", {}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SchemaSense ablations with separated configs.")
    parser.add_argument("--limit", type=int, default=0, help="Only run the first N questions (0 = all).")
    parser.add_argument("--configs", nargs="+", default=ALL_CONFIGS, choices=ALL_CONFIGS)
    args = parser.parse_args()

    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    if args.limit:
        questions = questions[: args.limit]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []

    for i, item in enumerate(questions, start=1):
        image_path = str(DIAGRAMS / item["diagram"])
        question = str(item["question"])
        gold = str(item["answer"])
        qtype = str(item.get("type", ""))
        rec: dict[str, Any] = {
            "id": item.get("id"),
            "diagram": item.get("diagram"),
            "type": qtype,
            "difficulty": item.get("difficulty"),
            "question": question,
            "gold": gold,
            "configs": {},
        }
        for config in args.configs:
            metrics = run_config(config, image_path, question, qtype)
            correct, judge = grade(question, gold, metrics["answer"], qtype)
            metrics["correct"] = bool(correct)
            metrics["judge"] = judge
            rec["configs"][config] = metrics
            print(
                f"[{i:>2}/{len(questions)}] {rec['id']:<4} {config:<11} "
                f"pred={metrics['answer'][:32]!r:<34} ok={correct} "
                f"calls={metrics['vlm_calls']} t={metrics['elapsed_seconds']}s"
            )
        # Cross-config relations (only meaningful when both were run).
        cfgs = rec["configs"]
        if "hybrid" in cfgs and "single_shot" in cfgs:
            rec["hybrid_equals_single_shot"] = (
                cfgs["hybrid"]["answer"].strip().casefold()
                == cfgs["single_shot"]["answer"].strip().casefold()
            )
        if "hybrid" in cfgs and "graph_only" in cfgs:
            rec["hybrid_equals_graph_only"] = (
                cfgs["hybrid"]["answer"].strip().casefold()
                == cfgs["graph_only"]["answer"].strip().casefold()
            )
        records.append(rec)
        # Incremental save so a long run is never lost.
        OUT_JSON.write_text(json.dumps({"records": records}, indent=2), encoding="utf-8")

    summary = summarize(records, args.configs)
    OUT_JSON.write_text(json.dumps({"summary": summary, "records": records}, indent=2), encoding="utf-8")
    write_markdown(summary, records, args.configs)
    print("\n=== SUMMARY ===")
    print(json.dumps(summary["overall"], indent=2))
    print(f"\nWrote {OUT_JSON.relative_to(ROOT)} and {OUT_MD.relative_to(ROOT)}")


def summarize(records: list[dict[str, Any]], configs: list[str]) -> dict[str, Any]:
    n = len(records)
    rule_types = {"counting", "specification"}
    overall: dict[str, Any] = {}
    per_type: dict[str, dict[str, Any]] = {}
    for config in configs:
        runs = [r["configs"][config] for r in records if config in r["configs"]]
        correct = sum(1 for m in runs if m["correct"])
        rule_runs = [
            r["configs"][config] for r in records if r["type"] in rule_types and config in r["configs"]
        ]
        rule_correct = sum(1 for m in rule_runs if m["correct"])
        overall[config] = {
            "accuracy": f"{correct}/{n}",
            "accuracy_pct": round(100 * correct / n, 1) if n else 0.0,
            "rule_graded_accuracy": f"{rule_correct}/{len(rule_runs)}",
            "rule_graded_pct": round(100 * rule_correct / len(rule_runs), 1) if rule_runs else 0.0,
            "mean_latency_s": round(sum(m["elapsed_seconds"] for m in runs) / len(runs), 2) if runs else 0.0,
            "mean_vlm_calls": round(sum(m["vlm_calls"] for m in runs) / len(runs), 2) if runs else 0.0,
            "total_vlm_calls": sum(m["vlm_calls"] for m in runs),
        }

    by_type: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_type[r["type"]].append(r)
    for qtype, rows in sorted(by_type.items()):
        per_type[qtype] = {"n": len(rows)}
        for config in configs:
            c = sum(1 for r in rows if config in r["configs"] and r["configs"][config]["correct"])
            per_type[qtype][config] = f"{c}/{len(rows)}"

    # Provenance / fusion behavior (hybrid only).
    fusion: dict[str, Any] = {}
    if "hybrid" in configs:
        hyb = [r for r in records if "hybrid" in r["configs"]]
        src = defaultdict(int)
        for r in hyb:
            src[r["configs"]["hybrid"]["final_answer_source"]] += 1
        fusion["final_answer_source_counts"] = dict(src)
        fusion["hybrid_uses_visual_pct"] = (
            round(100 * src.get("visual_fallback", 0) / len(hyb), 1) if hyb else 0.0
        )
        if all("hybrid_equals_single_shot" in r for r in hyb):
            eq = sum(1 for r in hyb if r["hybrid_equals_single_shot"])
            fusion["hybrid_equals_single_shot_pct"] = round(100 * eq / len(hyb), 1) if hyb else 0.0
        n_empty = sum(1 for r in hyb if r["configs"]["hybrid"]["graph_nodes"] == 0)
        fusion["empty_graph_questions"] = n_empty
        fusion["nonempty_graph_questions"] = len(hyb) - n_empty

    # Agreement between graph_only and single_shot, where both available.
    agreement: dict[str, Any] = {}
    if "graph_only" in configs and "single_shot" in configs:
        both = [r for r in records if "graph_only" in r["configs"] and "single_shot" in r["configs"]]
        same = sum(
            1
            for r in both
            if r["configs"]["graph_only"]["answer"].strip().casefold()
            == r["configs"]["single_shot"]["answer"].strip().casefold()
        )
        agreement["graph_only_vs_single_shot_same_pct"] = (
            round(100 * same / len(both), 1) if both else 0.0
        )
        # On non-empty graphs only (where the graph could actually contribute).
        nonempty = [r for r in both if r["configs"]["graph_only"]["graph_nodes"] > 0]
        same_ne = sum(
            1
            for r in nonempty
            if r["configs"]["graph_only"]["answer"].strip().casefold()
            == r["configs"]["single_shot"]["answer"].strip().casefold()
        )
        agreement["graph_only_vs_single_shot_same_pct_nonempty_graph"] = (
            round(100 * same_ne / len(nonempty), 1) if nonempty else None
        )
        agreement["n_nonempty_graph"] = len(nonempty)

    return {"n": n, "overall": overall, "per_type": per_type, "fusion": fusion, "agreement": agreement}


def write_markdown(summary: dict[str, Any], records: list[dict[str, Any]], configs: list[str]) -> None:
    n = summary["n"]
    lines = ["# Ablation / baseline results", "", f"N = {n} questions. Configurations: {', '.join(configs)}.", ""]
    lines.append("## Overall accuracy, latency, and VLM cost")
    lines.append("")
    lines.append("| Config | Accuracy | Acc % | Rule-graded acc | Mean latency (s) | Mean VLM calls |")
    lines.append("|---|---|---:|---|---:|---:|")
    for config in configs:
        o = summary["overall"][config]
        lines.append(
            f"| {config} | {o['accuracy']} | {o['accuracy_pct']} | {o['rule_graded_accuracy']} "
            f"| {o['mean_latency_s']} | {o['mean_vlm_calls']} |"
        )
    lines.append("")
    lines.append("## Per-type accuracy")
    lines.append("")
    header = "| Type | N | " + " | ".join(configs) + " |"
    sep = "|---|---:|" + "|".join(["---"] * len(configs)) + "|"
    lines.append(header)
    lines.append(sep)
    for qtype, row in summary["per_type"].items():
        cells = " | ".join(row.get(config, "-") for config in configs)
        lines.append(f"| {qtype} | {row['n']} | {cells} |")
    lines.append("")
    if summary["fusion"]:
        lines.append("## Fusion / provenance behavior (hybrid)")
        lines.append("")
        for k, v in summary["fusion"].items():
            lines.append(f"- {k}: {v}")
        lines.append("")
    if summary["agreement"]:
        lines.append("## Graph-only vs single-shot answer agreement")
        lines.append("")
        for k, v in summary["agreement"].items():
            lines.append(f"- {k}: {v}")
        lines.append("")
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
