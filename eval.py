"""Compares SchemaSense with a single question about the whole picture, on every question of the test set.

    python eval.py
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable

from PIL import Image

from src.baseline import baseline_answer
from src.common import DIAGRAMS_DIR, OUTPUTS_DIR, QUESTIONS_PATH
from src.orchestrator import schemasense
from src.vlm import ask_vlm

RESULTS_PATH = OUTPUTS_DIR / "eval" / "results.json"
TABLE_PATH = OUTPUTS_DIR / "results_table.md"

NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
}

RULE_GRADED_TYPES = {"counting", "specification"}


def grade(question: str, gold: str, predicted: str, qtype: str = "") -> tuple[bool, str]:
    """Return (correct, judge_kind). Rule-based for counting/specification, LLM otherwise.

    The LLM judge is the same Qwen3-VL that produced the answers, so we route
    every question we can to a deterministic rule first and only ask the model
    when the answer space is open-ended.
    """
    if qtype in RULE_GRADED_TYPES:
        rule_result = _rule_grade(qtype, gold, predicted)
        if rule_result is not None:
            return rule_result, f"rule:{qtype}"

    return _llm_grade(question, gold, predicted), "llm"


def _rule_grade(qtype: str, gold: str, predicted: str) -> bool | None:
    if qtype == "counting":
        gold_n = _first_number(gold)
        pred_n = _first_number(predicted)
        if gold_n is None or pred_n is None:
            return None
        return gold_n == pred_n

    if qtype == "specification":
        gold_clean = _normalize(gold)
        pred_clean = _normalize(predicted)
        if not gold_clean or not pred_clean:
            return None
        gold_value, gold_unit = _split_value_unit(gold_clean)
        pred_value, pred_unit = _split_value_unit(pred_clean)
        if gold_value is not None and pred_value is not None:
            if not _close(gold_value, pred_value):
                return False
            if gold_unit and pred_unit and gold_unit != pred_unit:
                return False
            return True
        return gold_clean in pred_clean or pred_clean in gold_clean

    return None


def _llm_grade(question: str, gold: str, predicted: str) -> bool:
    prompt = (
        "You are grading a short-answer prediction for an engineering diagram question.\n"
        "Reply with only YES or NO. Treat synonyms, abbreviations, and minor wording "
        "differences as correct. Treat substantively wrong answers as NO.\n"
        f"Question: {question}\n"
        f"Gold answer: {gold}\n"
        f"Predicted answer: {predicted}\n"
    )
    result = ask_vlm(prompt)
    return result.strip().upper().startswith("YES")


def _first_number(value: str) -> int | None:
    text = str(value or "").lower()
    match = re.search(r"-?\d+", text)
    if match:
        return int(match.group())
    for word, number in NUMBER_WORDS.items():
        if re.search(rf"\b{word}\b", text):
            return number
    return None


def _normalize(value: str) -> str:
    return " ".join(str(value or "").lower().strip().split())


def _split_value_unit(text: str) -> tuple[float | None, str]:
    match = re.match(r"^\s*(-?\d+(?:\.\d+)?)\s*([a-z%°/]*[a-z%/]?)\s*$", text)
    if not match:
        return None, ""
    return float(match.group(1)), match.group(2).strip()


def _close(a: float, b: float, tol: float = 0.05) -> bool:
    if a == b:
        return True
    scale = max(abs(a), abs(b), 1.0)
    return abs(a - b) / scale <= tol


def grade_row(item: dict, ss: dict, bl: dict) -> dict:
    """Grade the full pipeline, its graph answer alone, and a separate baseline call."""
    question, gold, qtype = str(item["question"]), str(item["answer"]), str(item.get("type", ""))
    total_seconds = ss["timing"]["total_seconds"]
    graph_answer = ss["graph_answer"]["answer"]
    ss_correct, ss_judge = grade(question, gold, ss["answer"], qtype)
    graph_correct, graph_judge = grade(question, gold, graph_answer, qtype)
    bl_correct, bl_judge = grade(question, gold, bl["answer"], qtype)
    return {
        **item,
        "predicted_ss": ss["answer"],
        "predicted_graph": graph_answer,
        "predicted_bl": bl["answer"],
        "ss_correct": ss_correct,
        "graph_correct": graph_correct,
        "bl_correct": bl_correct,
        "ss_judge": ss_judge,
        "graph_judge": graph_judge,
        "bl_judge": bl_judge,
        "ss_source": ss["answer_source"],
        "ss_seconds": total_seconds,
        "graph_seconds": round(max(0.0, total_seconds - ss["timing"]["visual_fallback_seconds"]), 3),
        "bl_seconds": bl["elapsed_seconds"],
    }


def load_questions() -> list[dict]:
    return json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))


def run_eval(
    questions: list[dict],
    on_step: Callable[[dict, str], None] = lambda item, step: None,
    on_row: Callable[[list[dict]], None] = lambda rows: None,
    should_stop: Callable[[], bool] = lambda: False,
) -> list[dict]:
    """
    Answer and grade the questions. The results are saved after each one, so stopping loses nothing.

    on_step is called when a step of a question starts, on_row when a question is finished.
    """
    rows: list[dict] = []
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    for item in questions:
        if should_stop():
            break
        started = time.perf_counter()
        path = DIAGRAMS_DIR / item["diagram"]
        on_step(item, "SchemaSense")
        ss = schemasense(path, item["question"])
        on_step(item, "Baseline")
        with Image.open(path) as opened:
            bl = baseline_answer(opened.copy(), item["question"])
        on_step(item, "Judging")
        row = grade_row(item, ss, bl)
        row["elapsed_seconds"] = round(time.perf_counter() - started, 3)
        rows.append(row)
        RESULTS_PATH.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        TABLE_PATH.write_text(results_table(rows), encoding="utf-8")
        on_row(rows)
    return rows


def summarize(rows: list[dict]) -> dict:
    """Correct answers, accuracy and mean time of the three methods, overall and by question type."""
    methods = {"schemasense": "ss", "graph": "graph", "baseline": "bl"}
    count = len(rows)
    summary: dict = {"completed": count}
    for name, prefix in methods.items():
        correct = sum(row[f"{prefix}_correct"] for row in rows)
        summary[f"{name}_correct"] = correct
        summary[f"{name}_accuracy"] = round(correct / count * 100, 1) if count else 0.0
        seconds = sum(row[f"{prefix}_seconds"] for row in rows)
        summary[f"{name}_avg_seconds"] = round(seconds / count, 2) if count else 0.0

    summary["by_type"] = []
    for qtype in sorted({row["type"] for row in rows}):
        same = [row for row in rows if row["type"] == qtype]
        scores = {name: sum(row[f"{prefix}_correct"] for row in same) for name, prefix in methods.items()}
        summary["by_type"].append({"type": qtype, "total": len(same), **scores})
    return summary


def results_table(rows: list[dict]) -> str:
    lines = [
        "| ID | Diagram | Type | Gold | SchemaSense | SS OK | Graph only | Graph OK | Baseline | BL OK | Judge |",
        "|---|---|---|---|---|---:|---|---:|---|---:|---|",
    ]
    columns = ("id", "diagram", "type", "answer", "predicted_ss", "ss_correct", "predicted_graph", "graph_correct",
               "predicted_bl", "bl_correct", "ss_judge")
    lines.extend("| " + " | ".join(_cell(row[column]) for column in columns) + " |" for row in rows)

    summary = summarize(rows)
    lines += [
        "",
        f"SchemaSense accuracy: {summary['schemasense_correct']}/{len(rows)}",
        f"Graph-only accuracy: {summary['graph_correct']}/{len(rows)}",
        f"Baseline accuracy: {summary['baseline_correct']}/{len(rows)}",
        "",
        "## Per-type accuracy",
        "",
        "| Type | SchemaSense | Graph only | Baseline | N |",
        "|---|---:|---:|---:|---:|",
    ]
    for item in summary["by_type"]:
        total = item["total"]
        lines.append(f"| {item['type']} | {item['schemasense']}/{total} | {item['graph']}/{total} "
                     f"| {item['baseline']}/{total} | {total} |")
    return "\n".join(lines) + "\n"


def _cell(value: object) -> str:
    if isinstance(value, bool):
        return "YES" if value else "NO"
    return str(value).replace("|", "\\|").replace("\n", " ").strip()


if __name__ == "__main__":
    summary = summarize(run_eval(load_questions()))
    print(json.dumps(summary, indent=2))
    print(f"Table: {TABLE_PATH}")
