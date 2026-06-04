# Ablation / baseline results

N = 104 questions. Configurations: single_shot, graph_only, hybrid.

## Overall accuracy, latency, and VLM cost

| Config | Accuracy | Acc % | Rule-graded acc | Mean latency (s) | Mean VLM calls |
|---|---|---:|---|---:|---:|
| single_shot | 97/104 | 93.3 | 28/33 | 0.93 | 1.0 |
| graph_only | 80/104 | 76.9 | 22/33 | 3.5 | 1.81 |
| hybrid | 97/104 | 93.3 | 28/33 | 8.99 | 2.81 |

## Per-type accuracy

| Type | N | single_shot | graph_only | hybrid |
|---|---:|---|---|---|
| anomaly | 7 | 7/7 | 7/7 | 7/7 |
| connectivity | 20 | 19/20 | 14/20 | 19/20 |
| counting | 28 | 23/28 | 18/28 | 23/28 |
| identification | 44 | 43/44 | 37/44 | 43/44 |
| specification | 5 | 5/5 | 4/5 | 5/5 |

## Fusion / provenance behavior (hybrid)

- final_answer_source_counts: {'visual_fallback': 104}
- hybrid_uses_visual_pct: 100.0
- hybrid_equals_single_shot_pct: 100.0
- empty_graph_questions: 43
- nonempty_graph_questions: 61

## Graph-only vs single-shot answer agreement

- graph_only_vs_single_shot_same_pct: 72.1
- graph_only_vs_single_shot_same_pct_nonempty_graph: 59.0
- n_nonempty_graph: 61

