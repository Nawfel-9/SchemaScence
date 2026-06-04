"""Per-question error analysis from experiments/results/ablations.json.

Produces paper/tables/error_analysis.md:
  * every question where any configuration was wrong, with each config's answer,
  * the hybrid final-answer source and graph size,
  * a coarse failure-source tag inferred from the recorded artifacts.

No new model calls; purely derived from the recorded run.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ABL = ROOT / "experiments" / "results" / "ablations.json"
OUT = ROOT / "paper" / "tables" / "error_analysis.md"


def tag(rec: dict, config: str) -> str:
    c = rec["configs"][config]
    if config == "graph_only":
        if c["graph_nodes"] == 0:
            return "empty-graph -> forced full-image read"
        if rec["type"] == "counting":
            return "graph counting (nodes!=true count or visual recount)"
        if rec["type"] == "connectivity" and c["graph_edges"] == 0:
            return "no edges -> connectivity unanswerable from graph"
        return "graph reasoning / wrong node match"
    return "visual read error (single full-image pass)"


def main() -> None:
    data = json.loads(ABL.read_text(encoding="utf-8"))
    records = data["records"]
    configs = list(data["summary"]["overall"].keys())

    wrong_any = [r for r in records if any(not r["configs"][c]["correct"] for c in configs)]
    lines = ["# Per-question error analysis", ""]
    lines.append(f"Questions with >=1 incorrect configuration: {len(wrong_any)} / {len(records)}.")
    lines.append("")
    lines.append("| ID | Diagram | Type | Gold | single_shot | graph_only | hybrid | graph (N/E) | hybrid src |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for r in wrong_any:
        def cell(c):
            m = r["configs"][c]
            mark = "OK" if m["correct"] else "X"
            return f"{m['answer'][:22]} [{mark}]"
        g = r["configs"]["graph_only"]
        lines.append(
            f"| {r['id']} | {r['diagram']} | {r['type']} | {r['gold'][:18]} "
            f"| {cell('single_shot')} | {cell('graph_only')} | {cell('hybrid')} "
            f"| {g['graph_nodes']}/{g['graph_edges']} | {r['configs']['hybrid']['final_answer_source']} |"
        )
    lines.append("")

    # Failure-source breakdown for the config the user cares about most.
    for config in configs:
        wrong = [r for r in records if not r["configs"][config]["correct"]]
        if not wrong:
            lines.append(f"**{config}**: 0 errors.")
            lines.append("")
            continue
        tags = Counter(tag(r, config) for r in wrong)
        lines.append(f"## {config}: {len(wrong)} errors, by inferred source")
        lines.append("")
        for t, n in tags.most_common():
            ids = ", ".join(r["id"] for r in wrong if tag(r, config) == t)
            lines.append(f"- {t}: {n}  ({ids})")
        lines.append("")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
