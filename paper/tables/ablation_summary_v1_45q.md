# Ablation / baseline results

N = 45 questions. Configurations: single_shot, graph_only, hybrid.

## Overall accuracy, latency, and VLM cost

| Config | Accuracy | Acc % | Rule-graded acc | Mean latency (s) | Mean VLM calls |
|---|---|---:|---|---:|---:|
| single_shot | 42/45 | 93.3 | 15/18 | 1.11 | 1.0 |
| graph_only | 34/45 | 75.6 | 11/18 | 3.66 | 1.8 |
| hybrid | 42/45 | 93.3 | 15/18 | 8.09 | 2.8 |

## Per-type accuracy

| Type | N | single_shot | graph_only | hybrid |
|---|---:|---|---|---|
| anomaly | 4 | 4/4 | 4/4 | 4/4 |
| connectivity | 11 | 11/11 | 8/11 | 11/11 |
| counting | 15 | 12/15 | 9/15 | 12/15 |
| identification | 12 | 12/12 | 11/12 | 12/12 |
| specification | 3 | 3/3 | 2/3 | 3/3 |

## Fusion / provenance behavior (hybrid)

- final_answer_source_counts: {'visual_fallback': 45}
- hybrid_uses_visual_pct: 100.0
- hybrid_equals_single_shot_pct: 100.0
- empty_graph_questions: 18
- nonempty_graph_questions: 27

## Graph-only vs single-shot answer agreement

- graph_only_vs_single_shot_same_pct: 68.9
- graph_only_vs_single_shot_same_pct_nonempty_graph: 55.6
- n_nonempty_graph: 27

