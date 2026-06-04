# SchemaSense experiments and evaluation package

This directory contains the reproducible evaluation used by the paper
(`paper/paper.md`). Everything here reads from the repository's own data, code, and
MD5-keyed cache; no numbers are hard-coded.

## Prerequisites

- The conda env `SS` (project dependencies).
- For any VLM-dependent step, a running `llama-server` with the Qwen3-VL model:

  ```powershell
  llama-server -m models/qwen3-vl-8b-q8/Qwen3VL-8B-Instruct-Q8_0.gguf `
    --mmproj models/qwen3-vl-8b-q8/mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf `
    --host 127.0.0.1 --port 8080 --ctx-size 8192 --n-gpu-layers 999
  ```

## Scripts

| Script | VLM needed? | Output | Purpose |
|---|:--:|---|---|
| `dataset_stats.py` | no | `paper/tables/dataset_stats.{json,md}` | Dataset and cached-artifact statistics (question/type/difficulty counts, image sizes, ink density, cached detection/graph sizes). |
| `extend_dataset.py` | no | `data/questions.json` (+`questions_v1.json` backup) | Idempotent, validated expansion of the benchmark from 45 to 104 image-verified questions (ids q46–q104). |
| `run_ablations.py` | **yes** | `experiments/results/ablations.json`, `paper/tables/ablation_summary.md` | Runs three **independent** configurations (`single_shot`, `graph_only`, `hybrid`) and records accuracy, latency, VLM-call counts, graph stats, and fusion provenance. Saves incrementally. |
| `analyze_errors.py` | no | `paper/tables/error_analysis.md` | Per-question error analysis grouped by inferred failure source. |
| `detection_eval.py` | no | `paper/tables/detection_metrics.md` | IoU-matched detection precision/recall/F1 **once** symbol-level ground truth is added under `experiments/annotations/`. Prints the annotation protocol until then. |
| `make_figures.py` | no | `paper/figures/*.png` | Builds paper figures from the JSON outputs above. |

The benchmark currently has **104 questions** over 15 diagrams. To reproduce the dataset
from the original 45, run `extend_dataset.py` (it is a no-op if the questions already
exist).

## Run order

```powershell
conda run -n SS python experiments/dataset_stats.py
conda run -n SS python experiments/run_ablations.py          # needs llama-server
conda run -n SS python experiments/make_figures.py
conda run -n SS python experiments/detection_eval.py         # after annotating, optional
```

`run_ablations.py` accepts `--limit N` (first N questions, for a smoke test) and
`--configs single_shot graph_only hybrid` (subset of configurations).

## Why a new harness instead of `eval.py`?

`eval.py` and the web evaluator (`src/api_server.py`) set the "baseline" to the
system's own full-image visual answer (`_baseline_from_schemasense*`). Because the
hybrid selector returns that same visual answer in almost all cases, the shipped
`outputs/results_table.md` shows identical SchemaSense and baseline predictions on all
45 questions. That comparison is confounded: both columns come from one VLM call.
`run_ablations.py` runs each configuration separately so the comparison is real, and it
additionally records per-stage cost and provenance. `eval.py` is left untouched as a
faithful record of the shipped behavior.

## Notes on determinism and cost

- Pipeline calls use `temperature = 0` (greedy). `llama.cpp` greedy decoding is
  near- but not strictly deterministic, so accuracy may vary by a question or two
  between runs.
- Detection and graph construction are read from `data/cache/` (keyed by image MD5), so
  they are identical across configurations within a run; only reasoning/verification
  differs.
- `vlm_calls` excludes the LLM judge: the counter in `src/vlm.py` is read after the
  pipeline and before grading.
