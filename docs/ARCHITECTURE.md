# SchemaSense architecture

> [← README](../README.md)

SchemaSense answers a question about an engineering drawing with one local vision-language model, and keeps what it saw at each step. The [report](https://nawfel-9.github.io/SchemaScence/) explains the method and the results. This page explains the code.

```mermaid
flowchart LR
    page["Web page<br/>web/demo"] --> server["api_server.py"]
    eval["eval.py"] --> orch
    server --> orch["orchestrator.py"]
    orch --> spotter["spotter.py<br/>symbols"] --> connector["connector.py<br/>graph"] --> reasoner["reasoner.py<br/>answer from the graph"]
    orch --> baseline["baseline.py<br/>answer from the whole picture"]
    spotter & connector & reasoner & baseline --> vlm["vlm.py"] --> model["llama.cpp<br/>Qwen3-VL 8B"]
```

## The pipeline

`schemasense(image_path, question)` in [`src/orchestrator.py`](../src/orchestrator.py) runs these steps. Start reading there.

| Step | Function | Result |
|---|---|---|
| Cut the drawing | `cartographer.tile_image` | squares of 768 pixels that overlap by 20% |
| Find the symbols | `spotter.spot_symbols` | type, label, box and confidence of each symbol |
| Put the squares together | `cartographer.merge_detections` | the same symbols, in pixels of the complete drawing |
| Connect them | `connector.build_graph` | a NetworkX graph |
| Answer from the graph | `reasoner.answer_question` | an answer, after up to two looks at part of the drawing |
| Answer from the whole picture | `baseline.baseline_answer` | an answer and a confidence |

The answer from the whole picture is the final one. The graph's answer replaces it only when the picture gives nothing. `answer_source` says which one was used. `use_hybrid=False` stops after the graph, which is how the experiments measure it alone.

### Symbols

The model gives rough boxes, on a scale from 0 to 1,000. For symbols with a clear outline, such as motors, tanks and round instruments, `spotter.py` then looks for the drawn shape near the box with OpenCV, and uses its exact limits.

```json
{"symbol_type": "motor", "label": "M", "confidence": 0.9, "tile_id": "t_00_01",
 "bbox_percent": [10.0, 20.0, 30.0, 40.0], "bbox_absolute": [691, 154, 845, 307]}
```

### Graph

Each symbol is a node. For each one, `connector.py` cuts out its surroundings, numbers the other symbols found there, and asks the model which numbers are connected to it. A failed request is recorded in `connector_warnings` and does not stop the others.

```json
{"nodes": [{"id": "0", "symbol_type": "motor", "label": "M", "bbox": [691, 154, 845, 307], "confidence": 0.9}],
 "edges": [{"source": "0", "target": "1", "connection_type": "pipe"}]}
```

### Cache

Symbols and graph depend on the drawing, not on the question. They are saved in `data/cache/`, under the MD5 hash of the image. Delete this folder after changing `cartographer.py`, `spotter.py` or `connector.py`, otherwise the old results are used again.

## The model

All requests go through `ask_vlm` and `ask_vlm_json` in [`src/vlm.py`](../src/vlm.py). The second one asks again when the answer is not valid JSON.

| Variable | Default |
|---|---|
| `LLAMA_CPP_BASE_URL` | `http://127.0.0.1:8080/v1` |
| `LLAMA_CPP_API_KEY` | `local-no-key` |
| `VLM_MODEL` | `local-vlm` |
| `VLM_TIMEOUT_SECONDS` | 75 |

## The web server

[`src/api_server.py`](../src/api_server.py) serves the page and these addresses. Errors are returned as `{"ok": false, "error": "..."}`.

| Address | Role |
|---|---|
| `GET /api/state` | sample drawings, questions and state of the model |
| `POST /api/analyze` | one question. Form fields: `question`, `sample_name` or a `diagram` file, `compare_baseline` |
| `GET /api/analyze/step` | the step in progress |
| `POST /api/eval/start`, `POST /api/eval/stop` | complete comparison, in the background. It stops after the current question |
| `GET /api/eval/status` | its progress and scores |

## Files produced

| File | Content |
|---|---|
| `outputs/spotting/`, `outputs/graphs/` | pictures of the symbols and of the graph |
| `outputs/analysis/latest_analysis.json` | the last answer with all its evidence |
| `outputs/eval/results.json`, `outputs/results_table.md` | results of `eval.py` or of the comparison in the page |

## Other files

| File | Role |
|---|---|
| `src/common.py` | folders and small helpers |
| `src/visualize.py` | drawing of the two pictures |
| `eval.py` | runs and grades the test set |
| `data/questions.json` | the 104 questions, with the expected answers |
| `experiments/` | the measurements of the report, see its [README](../experiments/README.md) |
| `tests/` | tests that need no model: `python -m unittest discover` |

## Common questions

**Is it really several agents?** Four modules with one role each, which call the same model with different prompts. They do not talk to each other freely: the orchestrator decides the order.

**Why build a graph if the picture gives the final answer?** The picture was right more often, but it does not say what it saw. The symbols and the graph can be checked.
