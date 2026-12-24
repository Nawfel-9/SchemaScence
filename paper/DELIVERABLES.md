# SchemaSense paper — deliverables, reproduction, and open blockers

This document records what was produced for the scientific paper, exactly which
experiments were run, the commands used, the results obtained, and what still blocks
publication. Every quantitative claim in `paper/paper.md` traces to a file listed here.

## 1. Files created

**Paper**
- `paper/paper.md` — the journal-style paper (Abstract → Conclusion + References +
  Appendices A–C). ~6.4k words.
- `paper/DELIVERABLES.md` — this file.

**Experiments / evaluation package** (`experiments/`)
- `dataset_stats.py` — dataset + cached-artifact statistics (no VLM).
- `run_ablations.py` — separated-configuration harness (single\_shot / graph\_only /
  hybrid) with accuracy, latency, VLM-call, graph, and provenance metrics.
- `analyze_errors.py` — per-question error analysis from the run.
- `detection_eval.py` — IoU precision/recall/F1 scorer + annotation protocol (awaits GT).
- `analyze_errors.py` — per-question error analysis from the run.
- `make_figures.py` — paper figures from the JSON outputs.
- `extend_dataset.py` — idempotent, validated 45→104 question expansion (image-verified).
- `README.md` — how to run the package; why it replaces the confounded `eval.py` path.

**Data**
- `data/questions.json` — expanded to 104 questions. `data/questions_v1.json` — backup of
  the original 45.

**Generated tables** (`paper/tables/`)
- `dataset_stats.{json,md}`, `ablation_summary.md`, `error_analysis.md`.

**Generated figures** (`paper/figures/`)
- `fig_accuracy_latency.png`, `fig_per_type_accuracy.png`,
  `fig_fusion_provenance.png`, `fig_graph_coverage.png`.

**Raw results** (`experiments/results/`)
- `ablations.json` (per-question records + summary), `ablation_run.log`.

## 2. Files modified

- `src/vlm.py` — added an opt-in, behavior-neutral VLM call counter
  (`reset_call_count()`, `get_call_count()`, increment in `ask_vlm`). Used for
  per-configuration VLM-call accounting; does not change model output.

`eval.py`, `src/orchestrator.py`, and the agents were **not** modified, so the shipped
behavior (including the evaluation confound we document) was preserved for these runs. `eval.py`
and the web evaluator were corrected afterwards.

## 3. Experiments actually run

| Experiment | Command | VLM | Result file |
|---|---|:--:|---|
| Dataset/artifact stats | `python experiments/dataset_stats.py` | no | `paper/tables/dataset_stats.*` |
| Baselines + ablations (45 Q × 3 configs) | `python experiments/run_ablations.py` | **yes** | `experiments/results/ablations.json` |
| Error analysis | `python experiments/analyze_errors.py` | no | `paper/tables/error_analysis.md` |
| Figures | `python experiments/make_figures.py` | no | `paper/figures/*.png` |
| Detection metric | `python experiments/detection_eval.py` | no | (prints: no GT yet) |
| Unit tests | `python -m unittest discover` | no | 19/20 pass |

(All `python` above were run as `conda run -n SS python …`, with `llama-server` serving
Qwen3-VL-8B-Instruct Q8\_0 at `127.0.0.1:8080` for the VLM step.)

## 4. Headline results (104-question benchmark; single run; greedy decoding)

- single\_shot **97/104 (93.3%)**, 0.93 s/q, 1.0 VLM call.
- graph\_only **80/104 (76.9%)**, 3.50 s/q, 1.8 VLM calls.
- hybrid **97/104 (93.3%)**, 8.99 s/q, 2.8 VLM calls.
- Hybrid selected the visual verifier on **104/104**; hybrid answer == single\_shot answer
  on **104/104**. Graph empty on **43/104** (6/15 diagrams). Graph-only vs single-shot
  agreement 72.1% overall, 59.0% on non-empty graphs.
- single\_shot/hybrid errors (7): five counting under-counts (q16, q25, q28, q90, q100)
  plus two hard reads (q59 latch coil U↔L, q79 PIC output vs inlet stream).

**Replication.** The earlier 45-question run gave 42/45 / 34/45 / 42/45 (93.3 / 75.6 /
93.3) with the same 100% visual-fallback selection; the 104-question expansion reproduced
the ordering, so the finding is not an artifact of one small sample. The v1 tables are
preserved at `paper/tables/{ablation_summary,error_analysis}_v1_45q.md`.

**Dataset expansion.** `data/questions.json` grew 45 → 104 via
`experiments/extend_dataset.py` (59 image-verified questions, q46–q104); the original is
backed up at `data/questions_v1.json`. New balance: counting 28, identification 44,
connectivity 20, specification 5, anomaly 7. The expanded set is more discriminating
(single-shot now errs on a few non-counting items too).

## 5. Claims that still need stronger evidence

1. **"Inspectable artifacts have diagnostic value."** We measured coverage (100%
   provenance, 60% graph-backed) but not usefulness. Needs a human study.
2. **Detection/connectivity precision/recall.** Not computed — no symbol/edge ground
   truth. The 3-diagram manual audit is illustrative only.
3. **Any accuracy benefit from the graph.** None observed here; a selective fusion policy
   would have to be built and shown to help before claiming benefit.
4. **Generality / robustness.** Single 8B model, single machine, n=45, single author. No
   cross-model, cross-seed, or cross-dataset evidence.
5. **The LLM-judged accuracy (27/45 questions).** Same model judges its own answers;
   only the 18 rule-graded questions are bias-free.

## 6. Remaining blockers for publication

- **B1 — Dataset.** 45 questions / 15 diagrams, authored with the system; gold answers
  not independently verified; diagram provenance/licensing undocumented. Enlarge and
  externally source; add datasheet.
- **B2 — Symbol/edge ground truth.** Required for detection and connectivity metrics.
  Annotation protocol is in `experiments/detection_eval.py` and paper §5.4.
- **B3 — Non-self judge.** Replace or supplement the same-model judge (human or a
  different model) for the open-ended questions.
- **B4 — Missing ablations.** no-tiling, no-connector, tile-size/overlap sweep, prompt
  variants. Each needs a small harness extension (regenerate detections under the varied
  setting) — not yet run; not fabricated.
- **B5 — Selective fusion experiment.** Implement a non-trivial
  `_should_use_visual_fallback` and measure whether a correct graph answer can override an
  incorrect visual one.
- **B6 — Pre-existing broken test.** `tests/test_spotter_bbox.py` references a missing
  `data/diagrams/test.png` fixture (1/20 error). Independent of this work.
- **B7 — Reference hygiene.** References in the paper are given to author/title/venue/year;
  verify exact identifiers/DOIs before camera-ready.

## 7. Recommended next experiments (in priority order)

1. Annotate symbol + edge GT for ~6 P&ID diagrams; run `detection_eval.py`; add a
   connectivity-edge PR/F1 script. (Unblocks B2, the biggest evidence gap.)
2. Build the selective-fusion variant and re-run `run_ablations.py` with it as a 4th
   config. (Tests whether the graph can ever help.)
3. Add no-tiling and no-connector ablations to quantify those stages directly.
4. Re-run the ablations ≥3× to report mean ± spread (greedy non-determinism).
5. Swap in a second judge model and re-grade the 27 open-ended questions.
