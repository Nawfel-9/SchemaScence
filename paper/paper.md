# A Local, Inspectable Vision-Language Pipeline for Engineering Diagram Question Answering

> **Note, December 2026.** Function and field names in this paper refer to the code at commit `67b5552`. The code has been simplified since then. The prompts, the requests sent to the model and the choice of the final answer are unchanged. `hybrid_decision` is now `answer_source`.


**Status:** preprint draft generated from the SchemaSense repository. All quantitative
results in this paper are produced by the scripts under `experiments/` and the data
under `data/`, and are reproducible with the commands in Section 5. Numbers were
obtained with a single local model (Qwen3-VL-8B-Instruct, Q8\_0) on one machine; they
characterise *feasibility on a small benchmark*, not general performance.

---

## Abstract

Vision-language models (VLMs) answer questions about engineering diagrams by
consuming the full image and emitting an answer, but they expose no intermediate
evidence: a user cannot see which symbols were read, how components were judged to be
connected, or whether the answer rests on the model's reading of the drawing or on a
prior. We study whether a **local, multi-stage VLM pipeline** can answer engineering
diagram questions while *preserving inspectable intermediate artifacts* — per-symbol
detections with bounding boxes, a typed component graph, per-stage timing, and a
recorded provenance for the final answer. We describe SchemaSense, a fully local
system (a single quantised Qwen3-VL model served by `llama.cpp`, with Python
orchestration and a NetworkX graph) that tiles a diagram, spots symbols against a
controlled vocabulary, builds a connectivity graph by querying the model on annotated
local crops, answers from the graph, and optionally verifies with a full-image pass.
We assemble a 104-question / 15-diagram benchmark (expanded from an initial 45-question
set) spanning counting, identification, connectivity, specification, and anomaly
questions, and evaluate three configurations with *independently executed* baselines
(the shipped evaluator confounds them; we document and correct this). On this benchmark
the single-shot full-image pass and the full hybrid system score identically (97/104,
93.3%), while the graph-only reasoner is markedly weaker (80/104, 76.9%); the hybrid's
final answer comes from the visual verifier on **all 104** questions, so it reproduces
the single-shot answer exactly while costing roughly ten times the latency (9.0 s vs
0.9 s) and 2.8× the VLM calls. The same pattern held on the smaller 45-question set
(93.3% / 75.6% / 93.3%), i.e. the finding replicated when the benchmark was more than
doubled. The graph is empty on 43/104 questions (the same 6 of 15 diagrams whose
notation lies outside the symbol vocabulary); the system records a detection-and-graph
evidence trail on the remaining 61 and a recorded visual-fallback provenance everywhere.
We report per-stage latency and VLM-call counts, an error analysis grouped by failure
source (single-shot errors are dominated by under-counts plus a few hard label reads),
and the proportion of answers backed by graph versus visual evidence. Our results
support the feasibility of provenance-aware local diagram QA on this dataset, and show
that on it the graph contributes auditable evidence rather than accuracy; they do not
establish state-of-the-art accuracy, robustness, or generalisation, and the evaluation
is limited by dataset size and by the use of the answering model as its own judge.

---

## 1. Introduction

### 1.1 Motivation

Engineering diagrams — piping and instrumentation diagrams (P&IDs), process flow
diagrams, electrical schematics, ladder logic, and control loops — encode safety- and
operations-critical information in a dense graphical notation. Automated question
answering over such diagrams is attractive for design review, commissioning, and
maintenance. General-purpose VLMs are now capable enough to answer many such
questions directly from the image. However, in engineering settings the *answer alone*
is rarely sufficient: a reviewer needs to know *why* the system gave an answer, which
glyphs it read, and whether the answer is grounded in the drawing or guessed. A
single-shot VLM provides none of this; it is a black box over a high-stakes artifact.

A second concern is deployment. Diagrams are frequently confidential. Sending them to a
hosted multimodal API may be precluded by client confidentiality or by regulatory
constraints. A system that runs entirely on local hardware removes this barrier but
inherits the limits of smaller, quantised open models.

### 1.2 Problem statement

We consider short-answer question answering over a single engineering diagram image,
performed entirely on local hardware, where the system must additionally emit
**inspectable intermediate artifacts** that let a human audit the answer. The research
question is:

> **RQ.** Can a local, multi-stage VLM pipeline answer engineering-diagram questions
> while preserving intermediate evidence — symbol detections, a typed component graph,
> and a recorded answer provenance — and what does each stage actually contribute to
> the final answer on a small, controlled benchmark?

### 1.3 Research gap

Prior work either (i) maximises end-to-end accuracy with a single model and no exposed
intermediate structure, (ii) builds symbol/graph extractors for specific diagram
families using supervised detectors that require large labelled corpora, or (iii)
studies agentic/tool-using VLMs whose intermediate "thoughts" are free text rather than
typed, image-grounded artifacts. We are not aware of a *local-first* engineering-diagram
QA system that couples a controlled-vocabulary symbol spotter, an explicit connectivity
graph, and a recorded fusion decision between graph reasoning and full-image
verification, and that has been evaluated with the graph and visual paths *separated*
so their individual contributions are measurable. We also observe — and correct — a
confound in the repository's own evaluation, where the "baseline" reuses the system's
own visual answer, making the two indistinguishable.

### 1.4 Contributions

We make the following contributions, each supported by code, artifacts, or experiments
in the repository and stated without claims of novelty beyond what we can show:

1. **A reproducible, local, provenance-aware diagram-QA pipeline** (Section 4)
   implemented around a single quantised Qwen3-VL model, in which every stage writes an
   inspectable artifact: tile geometry, per-symbol detections with normalised boxes, a
   typed NetworkX graph, and a per-answer provenance record (`hybrid_decision`).
2. **A corrected evaluation protocol** (Section 5) that runs the single-shot baseline,
   graph-only pipeline, and full hybrid as *independent* configurations. We document the
   confound in the shipped evaluator (`eval.py` / `api_server.py`) whereby the baseline
   reuses the system's own visual answer, and we provide a harness
   (`experiments/run_ablations.py`) that avoids it.
3. **A component-contribution study on a 104-question benchmark** (Section 6) reporting
   per-type accuracy, per-stage latency, and VLM-call counts for each configuration, and
   quantifying how often the hybrid system's answer comes from graph versus visual
   evidence and how often the graph is empty.
4. **Intermediate and provenance metrics with an honest account of their limits**
   (Sections 6.4, 8): graph node/edge statistics, empty-graph rate, fusion-source
   distribution, and graph-vs-visual agreement, plus a documented annotation protocol
   and scoring script (`experiments/detection_eval.py`) for the symbol-detection
   precision/recall that the repository currently lacks ground truth to compute.

### 1.5 Summary of evidence

On the evaluated benchmark, a strong full-image local VLM answers most questions
correctly (97/104), and the multi-stage pipeline matches it while adding an auditable
trail on the diagrams whose notation matches the symbol vocabulary. The graph-only path
is not a free lunch (80/104): on 6 of 15 diagrams the controlled-vocabulary spotter
produces no detections, the graph is empty (43/104 questions), and the reasoner must
consult the image regardless. The same ordering held on an earlier 45-question version
of the benchmark, so the conclusion is not an artifact of one small sample. These
results are best read as *feasibility evidence for provenance-aware local diagram QA*,
bounded by a still-modest dataset and by self-judging.

---

## 2. Related Work

We position SchemaSense against six strands of work. Each cited work is used to support
a specific claim about what exists and what gap remains.

### 2.1 Vision-language models for documents and diagrams

OCR-free document understanding models such as Donut [Kim et al., 2022] and
Pix2Struct [Lee et al., 2023] read pixels directly and generate structured text,
removing the brittle OCR-then-parse pipeline. General instruction-tuned VLMs — the
Qwen-VL series [Bai et al., 2023; Wang et al., 2024; Bai et al., 2025], on which our
local model is based — extend this to open-ended visual question answering with
bounding-box grounding. These models are the substrate we build on; the gap is that
they are evaluated and deployed as end-to-end black boxes, without exposing the
intermediate symbol- and graph-level evidence that an engineering reviewer needs.

### 2.2 Multimodal QA over visual documents

Benchmarks such as DocVQA [Mathew et al., 2021], InfographicVQA [Mathew et al., 2022],
ChartQA [Masry et al., 2022], DVQA [Kafle et al., 2018], and FigureQA
[Kahou et al., 2018] established visual document/figure QA as a task and showed that
counting, reading, and relational questions each stress different model abilities. AI2D
[Kembhavi et al., 2016] specifically targets *diagram* understanding with diagram
structure. These motivate our question typology (counting, identification, connectivity,
specification, anomaly) but target textbook figures, charts, and infographics rather
than engineering schematics, and they score only the final answer; none require the
system to emit an auditable evidence trail.

### 2.3 Technical-diagram and schematic digitisation

A line of work digitises engineering drawings with supervised detectors and graph
search: P&ID information extraction [Rahul et al., 2019], Digitize-PID
[Paliwal et al., 2021], and graph-based engineering-diagram parsing
[Mani et al., 2020]. These produce explicit symbols and connectivity — the kind of
structured output we also want — but rely on family-specific labelled training data and
fixed symbol detectors, and they target extraction rather than natural-language QA.
SchemaSense instead obtains symbols and edges *zero-shot* by prompting a general VLM,
trading detector accuracy for flexibility and locality; our results quantify the cost of
that trade (empty graphs on out-of-vocabulary notation).

### 2.4 Graph-based reasoning and visual grounding

Scene-graph representations [Johnson et al., 2015; Xu et al., 2017] and scene-graph
question answering [Hudson and Manning, 2019] show that an explicit graph of objects and
relations supports compositional, inspectable reasoning, and neuro-symbolic VQA
[Yi et al., 2018] executes programs over such structure. SchemaSense adopts the graph
idea for engineering connectivity but constructs the graph with VLM queries on local
crops rather than a trained relation network, and it uses the graph as *evidence and
provenance* rather than as the sole inference substrate.

### 2.5 Multi-stage and agentic VLM systems

Reasoning-and-acting frameworks [Yao et al., 2023], visual programming
[Gupta and Kembhavi, 2023], and modular VLM tool-use [Surís et al., 2023;
Yang et al., 2023b] decompose a visual task into stages or tool calls. Set-of-Mark
prompting [Yang et al., 2023a] overlays numbered marks on an image to elicit more
reliable grounded responses — directly analogous to our connector, which draws numbered
candidate boxes on a crop and asks the model which are connected. These works show that
decomposition and visual marking help; the gap is that their intermediate state is
typically transient free-text "reasoning", whereas SchemaSense persists *typed,
image-grounded* artifacts (detections, graph, provenance) to disk for audit.

### 2.6 Explainability, provenance, and auditability; local deployment

Calls for interpretable rather than post-hoc-explained models [Doshi-Velez and Kim,
2017; Rudin, 2019] and for documented data/model provenance [Gebru et al., 2021;
Mitchell et al., 2019] frame why an auditable trail matters in high-stakes settings;
work on object hallucination in VLMs [Li et al., 2023] shows why a black-box answer
should not be trusted blindly. On the systems side, `llama.cpp` [Gerganov, 2023] and
low-bit quantisation [Dettmers et al., 2022; Frantar et al., 2023] make it practical to
serve an 8B multimodal model locally. SchemaSense combines these: it runs locally and
treats inspectability as a first-class output. We are careful, following this
literature, to claim *inspectable intermediate artifacts and recorded provenance*
rather than full interpretability.

---

## 3. Task Definition and System Overview

### 3.1 Formal task

Let \(I\) be a single diagram image and \(q\) a natural-language question. The system
must produce a short textual answer \(a\) and an evidence record
\(E = (D, G, P, T)\), where \(D\) is a set of symbol detections, \(G\) a typed component
graph, \(P\) a provenance record naming the source of \(a\), and \(T\) per-stage timing.
Answers are short strings; grading (Section 5.4) is rule-based for numeric/spec
questions and model-judged otherwise.

- **Input:** one raster image (PNG/JPG/…); free-text question.
- **Output:** short answer string; plus \(E\) written to disk as JSON/PNG/pickle.
- **Question types:** counting, identification, connectivity, specification, anomaly.
- **Diagram types in the benchmark:** P&IDs, process-flow/block diagrams, electrical and
  digital-logic schematics, ladder logic, and control loops.

### 3.2 Why local and why inspectable

Local processing (Section 2.6) is motivated by diagram confidentiality: the only network
traffic during operation is between the Python process and a `llama.cpp` server on
`127.0.0.1`. Inspectability is motivated by auditability: a single-shot VLM answer cannot
be checked against the drawing without re-reading it, whereas a detection overlay, a
typed graph, and a provenance record let a reviewer trace the answer to specific glyphs
or to an explicit "answered from full image" decision. We therefore measure not only
accuracy but also what fraction of answers carry graph evidence versus visual fallback.

### 3.3 Pipeline overview

The pipeline has five stages (Cartographer → Spotter → Connector → Reasoner →
Visual Verifier) plus an MD5-keyed cache and a fusion policy. Figure 1 (see
`paper/figures/`) shows the data flow. The remainder of Section 4 specifies each stage.

---

## 4. Method

We describe each module by its inputs, outputs, parameters, assumptions, failure modes,
and where it is implemented. Prompts are embedded in the source files; we cite their
locations and summarise their structure, and reproduce the key prompts in Appendix A.

### 4.1 Cartographer (tiling and coordinate mapping)

*Implementation:* `src/agents/cartographer.py`.

- **Input:** a PIL image.
- **Output:** a list of tiles `{tile_id, image, x1, y1, x2, y2}`; utilities to map a
  tile-relative percentage box back to full-image pixels and to merge per-tile
  detections by IoU.
- **Parameters:** `tile_size = 768`, `overlap = 0.2` (stride \(= \lfloor 768(1-0.2)
  \rfloor = 614\)); merge `iou_threshold = 0.4`.
- **Behaviour:** if both image dimensions are \(\le 768\), a single tile is used;
  otherwise overlapping tiles are generated, the last row/column being snapped to the
  image edge, and short tiles padded to `tile_size` on a white background.
- **Assumptions:** symbols are smaller than a tile; a 20% overlap suffices to avoid
  splitting most symbols across tiles.
- **Failure modes:** a symbol straddling a tile boundary may be detected twice (handled
  by IoU merge) or clipped; padding introduces white borders that the spotter must
  ignore. In this benchmark 14/15 diagrams exceed 768 px on a side, so tiling is active
  for almost all images (Table 1).

### 4.2 Symbol Spotter (controlled-vocabulary detection)

*Implementation:* `src/agents/spotter.py`.

- **Input:** a tile image.
- **Output:** a list of detections `{symbol_type, label, bbox (percent), confidence}`.
- **Controlled vocabulary:** a fixed list of canonical symbol types across three groups
  (P&ID, electrical, hydraulic — e.g. `gate_valve`, `centrifugal_pump`,
  `pressure_indicator`, `resistor`, `diode`, `vessel_tank`), with an alias map
  normalising synonyms (`pump`→`centrifugal_pump`, `tank`→`vessel_tank`, …). The prompt
  (Appendix A.1) instructs the model to return only these types, with tight boxes around
  the symbol body in normalised 0–1000 coordinates.
- **Post-processing:** type normalisation against the vocabulary; a confidence threshold
  of 0.3; bounding-box normalisation that accepts 0–1, 0–100, and 0–1000 input scales and
  rejects boxes below minimum side/area; same-type IoU de-duplication; and an optional
  OpenCV geometry refinement (contour + Hough-circle search) that snaps boxes for a
  subset of round/rectangular symbol types (motors, instruments, pumps, vessels).
- **Parameters:** `CONFIDENCE_THRESHOLD = 0.3`, `MIN_BBOX_SIDE_PERCENT = 0.35`,
  `MIN_BBOX_AREA_PERCENT = 0.25`; refinement scoring thresholds in `_best_shape_candidate`.
- **Assumptions:** the diagram's notation overlaps the controlled vocabulary; symbol
  bodies are visually distinct from labels and lines.
- **Failure modes (observed):** on block/flow diagrams whose components are *text-labelled
  rectangles* rather than canonical glyphs (e.g. diagram 1, Figure 2), the spotter
  correctly returns nothing canonical, yielding an empty graph; small inline valves and
  relief valves are missed (recall gap, Section 6.4).

Algorithm 1 (symbol spotting and de-duplication) is given in Appendix B.

### 4.3 Connector (typed graph construction)

*Implementation:* `src/agents/connector.py`.

- **Input:** the full image and the merged detections.
- **Output:** a `networkx.Graph` whose nodes carry `symbol_type`, `label`,
  `bbox` (absolute pixels), and `confidence`, and whose edges carry a
  `connection_type ∈ {pipe, wire, line, unknown}`; plus `graph.graph["queries"]`
  (attempted/failed counts) and `["warnings"]`.
- **Behaviour:** each detection becomes a node. For each target node, a context window is
  expanded by 60% around its box; candidate nodes whose boxes intersect that window are
  collected; the crop is annotated with the target (★) and *numbered* candidate boxes
  (a Set-of-Mark-style prompt, Section 2.5); the model is asked which numbered candidates
  are directly connected and by what link type; parsed answers add edges.
- **Parameters:** context `expansion = 0.6`; per-query `retries = 1`, `temperature = 0`,
  `max_tokens = 512`.
- **Assumptions:** direct connectivity is decidable from a local crop; spatial proximity
  (box intersection of the expanded window) is a sufficient candidate filter.
- **Failure modes:** long-range connections beyond the context window are never proposed
  as candidates and thus never found; a missed or mislocated detection removes a node and
  all its edges; a failed VLM/JSON parse drops that node's edges (counted in
  `queries.failed`).

Algorithm 2 (graph construction) is in Appendix B.

### 4.4 Reasoner (graph-first answering)

*Implementation:* `src/agents/reasoner.py`.

- **Input:** the question, the graph, and the full image.
- **Output:** `{answer, reasoning, used_image_lookup, n_reflections, confidence}`.
- **Behaviour:** the graph is serialised to compact text (`graph_to_text`); the model is
  asked to either answer from the graph or request a visual lookup. If it requests a
  lookup, the named target is matched to graph nodes by a token-overlap score, the
  relevant region is cropped (or the full image if no node matches), and the model is
  asked again, up to `max_reflections = 2`. On any exception it fails safe to
  `answer = "unknown", confidence = 0`.
- **Assumptions:** the textual graph captures enough structure to answer connectivity and
  identification questions; node labels are informative enough to match a lookup target.
- **Failure modes:** an empty or sparse graph forces an immediate full-image lookup,
  collapsing the "graph-first" property to a visual read; a wrong node match crops the
  wrong region.

### 4.5 Visual Verifier and fusion policy

*Implementation:* `src/orchestrator.py` (`_hybrid_answer`, `_should_use_visual_fallback`,
`_select_hybrid_answer`); the verifier is `src/baseline.py:baseline_answer`.

- **Input:** the image, question, question type, graph, and the graph answer.
- **Output:** the final answer, a `visual_answer` payload, and a `hybrid_decision`
  provenance record (`{question_type, graph_weak, used_visual_fallback,
  final_answer_source, reason}`).
- **Behaviour (as implemented):** the verifier is a single full-image VLM call —
  *identical to the single-shot baseline*. The current policy `_should_use_visual_fallback`
  returns `True` on every branch, so the verifier always runs; `_select_hybrid_answer`
  returns the visual answer unless it is empty/"unknown"/"none", in which case it keeps
  the graph answer. Consequently the hybrid answer equals the single-shot answer in
  almost all cases, and the graph serves primarily as recorded evidence. We treat this as
  an empirical finding to be measured (Section 6.3), not as an intended invariant, and we
  note that the policy is a single function that could be made genuinely selective.
- **Assumptions:** the full-image VLM is a strong default; deferring to it bounds the
  damage from graph-construction errors.
- **Failure modes:** because the policy is not selective, the system cannot currently
  *prefer* a correct graph answer over an incorrect visual one; any verifier error
  propagates to the final answer.

Algorithm 3 (final-answer selection) is in Appendix B.

### 4.6 Caching, artifacts, and provenance

*Implementation:* `src/orchestrator.py`.

- The image is hashed (MD5); detections (`{hash}_detections.json`) and the graph
  (`{hash}_graph.pkl`) are cached in `data/cache/`. The cache key is the image, not the
  question, so many questions over one diagram reuse the same detections and graph.
- Per analysis the system writes a detection overlay, a graph image, and a
  `latest_analysis.json` containing the answer, the graph answer, the visual answer, the
  `hybrid_decision`, graph statistics, timing, and a per-agent timeline — the inspectable
  trail evaluated in Section 6.4.

---

## 5. Experimental Setup

### 5.1 Dataset

The benchmark is `data/questions.json` with 15 diagrams in `data/diagrams/`. Descriptive
statistics are computed by `experiments/dataset_stats.py` (Table 1, full table in
`paper/tables/dataset_stats.md`):

- **104 questions over 15 diagrams** (6–8 per diagram).
- **Types:** identification 44, counting 28, connectivity 20, anomaly 7, specification 5.
- **Difficulty:** easy 58, medium 40, hard 6.
- **Image sizes:** width 556–1296 px, height 357–836 px; 14/15 exceed 768 px on a side
  (tiling active).
- **Answer/ground-truth format:** each row has `{id, diagram, question, answer, type,
  difficulty}`; gold answers are short strings.

**Dataset construction and versioning.** The benchmark was built in two stages. An
initial 45 questions (`data/questions_v1.json`) were authored with the system; we then
added 59 questions (`experiments/extend_dataset.py`, ids q46–q104), each authored by
directly inspecting the diagram so that the gold answer is image-verifiable, and balanced
to add harder counting (e.g. four modems on the SCADA diagram, three flow elements on the
high-level-select P&ID), more specification reads (resistor values), connectivity
(controller→valve), and true-absence anomaly checks ("is a temperature sensor shown?" →
no) that probe for hallucinated presence rather than only "missing → no". While
authoring we also re-checked the original gold answers we could verify and found no
errors (e.g. the basin in diagram 10 does carry two DO instruments, AT and AE). The
expansion lets us test whether the headline finding survives a larger, more discriminating
set; it does (Section 6). This remains a small, author-curated benchmark and we treat it
as a limited, controlled probe throughout (Section 8).

### 5.2 Model and environment

- **Model:** Qwen3-VL-8B-Instruct, `Q8_0` GGUF (`models/qwen3-vl-8b-q8/`), with its
  multimodal projector, served by `llama.cpp`'s OpenAI-compatible server at
  `http://127.0.0.1:8080/v1`.
- **Decoding:** pipeline calls use `temperature = 0` (greedy); spotter/connector/reasoner
  cap `max_tokens` at 512–1536; client timeout 75 s.
- **Software:** Python (conda env `SS`); `openai`, `pillow`, `networkx`, `opencv-python`,
  `fastapi`, `matplotlib`. The OS and CPU/GPU of the host are not asserted here beyond
  "a single local machine"; latency numbers (Section 6) are therefore indicative.

### 5.3 Configurations (baselines and ablations)

We evaluate three independently executed configurations via
`experiments/run_ablations.py`:

- **single\_shot** — `baseline_answer(I, q)`: one full-image VLM call. By construction this
  is *also* the system's visual verifier, so it doubles as the visual-only baseline.
- **graph\_only** — `schemasense(use_hybrid=False)`: final answer from the graph-first
  reasoner (which may still consult image crops for matched nodes, but has no full-image
  verifier).
- **hybrid** — `schemasense(use_hybrid=True)`: the full shipped system with the fusion
  policy of Section 4.5.

**Correction of a shipped confound.** The repository's `eval.py` and the web evaluator
(`api_server.py`) set the "baseline" to the system's own `visual_answer`
(`_baseline_from_schemasense*`). Because the hybrid answer is itself the visual answer in
almost all cases, the shipped `outputs/results_table.md` shows identical SchemaSense and
baseline predictions on all 45 questions (44/45 each). Our harness instead runs each
configuration separately so the comparison is meaningful. Both evaluators have since been changed to call the baseline separately and to grade the graph answer alone.

Additional ablations (no-tiling, no-connector, tile-size/overlap sweeps, prompt variants)
are **not yet run**; they require regenerating detections under modified settings. We
specify them as future work (Section 9) rather than report fabricated numbers.

### 5.4 Metrics and grading

- **Accuracy:** per `eval.py:grade` — rule-based for counting (first-number match) and
  specification (value/unit within 5%); an LLM judge (the *same* Qwen3-VL) for
  identification, connectivity, and anomaly. We report overall accuracy *and* the
  rule-graded subset separately, because the LLM judge shares the answering model and is
  therefore a biased estimator (Section 8).
- **Cost:** mean end-to-end latency and mean VLM-call count per question (the latter via a
  counter added to `src/vlm.py`, read before grading so judge calls are excluded).
- **Structure/provenance:** graph nodes/edges, empty-graph rate, distribution of
  `final_answer_source`, hybrid-vs-single-shot answer agreement, and graph-only-vs-
  single-shot agreement (overall and on non-empty graphs).
- **Detection quality:** an IoU-matched precision/recall/F1 is *defined and scriptable*
  (`experiments/detection_eval.py`) but not computable without symbol-level ground truth,
  which the repository lacks; we report a small manual precision audit and an annotation
  plan instead (Section 6.4, Section 9).

### 5.5 Reproduction commands

```powershell
# 0. Serve the model (must be running for any VLM-dependent step)
llama-server -m models/qwen3-vl-8b-q8/Qwen3VL-8B-Instruct-Q8_0.gguf `
  --mmproj models/qwen3-vl-8b-q8/mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf `
  --host 127.0.0.1 --port 8080 --ctx-size 8192 --n-gpu-layers 999

# 1. Dataset + cached-artifact statistics (no VLM)
conda run -n SS python experiments/dataset_stats.py

# 2. Baselines + ablations (VLM)
conda run -n SS python experiments/run_ablations.py

# 3. Detection metric (prints annotation instructions until GT is provided)
conda run -n SS python experiments/detection_eval.py

# 4. Figures
conda run -n SS python experiments/make_figures.py
```

---

## 6. Results

All numbers below are from one run of `experiments/run_ablations.py` over the 104
questions (`experiments/results/ablations.json`, summarised in
`paper/tables/ablation_summary.md`); figures are in `paper/figures/`. Greedy decoding is
near- but not strictly deterministic, so a re-run may move a question or two
(Section 8). Where noted, the 45-question result is from an earlier run of the same
harness (`paper/tables/ablation_summary_v1_45q.md`).

### 6.1 Main QA accuracy

**Table 2. Overall accuracy, cost, and per-configuration totals (N = 104).**

| Config | Accuracy | Acc % | Rule-graded (33) | Mean latency (s) | Mean VLM calls | Total VLM calls |
|---|---|---:|---|---:|---:|---:|
| single\_shot | 97/104 | 93.3 | 28/33 (84.8) | 0.93 | 1.0 | 104 |
| graph\_only | 80/104 | 76.9 | 22/33 (66.7) | 3.50 | 1.8 | 188 |
| hybrid | 97/104 | 93.3 | 28/33 (84.8) | 8.99 | 2.8 | 292 |

The single-shot full-image pass and the hybrid system are tied at 97/104. The graph-only
pipeline is ~16 points lower overall and ~18 points lower on the unbiased rule-graded
subset. These figures closely match the earlier 45-question run (93.3 / 75.6 / 93.3),
i.e. the ordering replicated on a 2.3× larger set. Figure `fig_accuracy_latency.png`
plots accuracy against latency.

### 6.2 Per-type accuracy

**Table 3. Accuracy by question type (N = 104).**

| Type | N | single\_shot | graph\_only | hybrid |
|---|---:|---|---|---|
| anomaly | 7 | 7/7 | 7/7 | 7/7 |
| connectivity | 20 | 19/20 | 14/20 | 19/20 |
| counting | 28 | 23/28 | 18/28 | 23/28 |
| identification | 44 | 43/44 | 37/44 | 43/44 |
| specification | 5 | 5/5 | 4/5 | 5/5 |

The graph-only pipeline loses most ground on counting (18/28) and connectivity (14/20) —
exactly the types where a missed detection or a missing edge removes the evidence needed
to answer — and also drops several identification questions (37/44) through wrong
node-to-label matches (Section 7.2). It matches the others on anomaly (existence checks,
answered from the image regardless). See `fig_per_type_accuracy.png`.

### 6.3 Cost and fusion behaviour

The fusion policy (Section 4.5) selected the **visual verifier for all 104 questions**
(`final_answer_source = visual_fallback` ×104), and the hybrid answer equalled the
single-shot answer on **104/104 (100%)**. The hybrid therefore buys no accuracy over the
single-shot baseline on this benchmark while spending ~9.7× the latency (8.99 s vs
0.93 s) and 2.8× the VLM calls (2.8 vs 1.0). Cost is essentially flat across the
empty-graph (43) and non-empty-graph (61) questions — ~2.98 vs 2.69 VLM calls and
~8.9 vs 9.0 s — because the spotter, connector, reasoner, and verifier all run either
way; an empty graph does not save work, it only removes evidence. The fusion-source
distribution is shown in `fig_fusion_provenance.png`.

### 6.4 Structural and provenance metrics

- **Graph coverage (from `dataset_stats.py`).** Cached graphs exist for all 15 diagrams;
  nodes mean 6.87 (range 0–33), edges mean 3.33 (range 0–20). **6/15 diagrams produce an
  empty graph** (0 nodes) — diagrams 1, 2, 6, 11, 13, 14 — accounting for 43/104 questions.
  These are text-labelled block/flow diagrams and some schematics whose notation lies
  outside the spotter's controlled vocabulary (Figure 2 / `outputs/spotting/1.png`).
  See `fig_graph_coverage.png`.
- **Answer provenance.** On the 61 non-empty-graph questions the system stores a typed
  graph (nodes, typed edges) and detection overlay alongside the answer; on the 43
  empty-graph questions it stores the explicit "answered from full image" provenance
  record. Thus 100% of answers carry a recorded provenance source, and 61/104 (59%)
  additionally carry graph/detection evidence.
- **Graph-vs-visual agreement.** Graph-only and single-shot answers agree on 72.1% of
  questions overall, but only 59.0% on the 61 non-empty-graph questions — i.e. where the
  graph is substantive, the two paths *disagree* ~40% of the time, and (Section 6.1) the
  graph path is the less accurate of the two on this benchmark.
- **Detection quality (manual audit; partial).** No symbol-level ground truth exists, so
  IoU precision/recall cannot be computed (`detection_eval.py` documents the protocol).
  In a small manual audit of the detection overlays we inspected — diagram 1 (0
  detections; a block diagram with no canonical symbols, correctly empty), diagram 5
  (`outputs/spotter/5_symbols.png`), and diagram 9 (`outputs/spotting/9.png`) — every
  drawn detection we examined was a true positive (globe valve, vessel/tank, level and
  pressure indicators, motor, pump), i.e. no false positives among audited boxes, but
  small inline valves and a relief valve on diagram 5 were missed, indicating a recall
  gap. This audit covers 3 diagrams and is illustrative, not a benchmark; a full
  evaluation needs the annotation in Section 5.4.

---

## 7. Analysis and Discussion

### 7.1 What each component contributes

The component study gives a clear, if humbling, answer to the RQ on this benchmark. The
*full-image local VLM* is the workhorse: alone it answers 97/104. The *graph pipeline*,
run alone, is worse (80/104) — it does not improve accuracy; it removes evidence the
image already contained. The *hybrid* adds nothing to accuracy because its policy always
defers to the visual answer. The graph's contribution is therefore not accuracy but
**auditability**: on 61/104 questions it yields a typed graph and detections that a
reviewer can inspect, and on the other 43 it makes the absence of structure explicit
(empty graph, recorded visual fallback). This is a defensible but narrow contribution,
and we state it as such.

### 7.2 Error analysis

Full per-question detail is in `paper/tables/error_analysis.md`; 27/104 questions had at
least one configuration wrong. We group failures by source:

- **Single-shot / hybrid (7 errors): under-counting plus a few hard label reads.** Five
  are counting under-counts on dense diagrams — q16 (8→7), q25 (2→1), q28 (2→1), q90
  (3→2), q100 (4→3) — confirming that the full-image VLM systematically *under*-counts
  repeated or small elements. The other two are hard reads: q59 (the close-rung latch
  coil is "U" but the model reads the visually similar "L") and q79 (asked what the PIC
  output operates, the model returns the inlet stream "unregulated air supply" instead of
  the globe valve). These are not addressed by the graph, which is never selected.
- **Graph-only (24 errors):**
  - *Wrong node match / graph reasoning (11: e.g. q23, q73, q76, q86, q88, q102).* q23 is
    diagnostic: the reasoner returned the literal string "Node 2" instead of the label
    "MVC", leaking the graph's internal identifier. q86 confused the two chip types
    ("74LS107D" for "74LS08D"); q102 returned a different valid-looking tag ("FCV" for
    "FIC"); q88 returned a line number ("P-1") instead of "Alcohol storage"; q76 returned
    a verbose phrase instead of the tag "MOV".
  - *Counting via empty/partial graph (10: e.g. q10, q22, q58, q64, q74, q90).* With an
    empty graph the reasoner recounts from the image (sometimes right, e.g. q16/q25/q100
    where it beat single-shot, sometimes wrong); with a populated graph the node count
    need not equal the asked-for count (q22: 29 nodes but the answer is "3"; q74: counted
    4 flow elements where there are 3).
  - *No-edge connectivity (2: q12, q60).* The graph had nodes but 0 edges, so the
    parallel-contact connectivity questions were unanswerable from structure ("None").
  - *Empty-graph forced read (1: q86 region).* Listed above; the AND-gate identification
    failed when the schematic produced no graph.
- **All three wrong (3: q28, q59, q90).** A dense DO-instrument count, the U/L latch read,
  and a three-PCV count — genuinely hard items where neither the image pass nor the graph
  helps.

The graph's failure modes are concentrated exactly where Section 4 predicted: missed
detections (empty/partial graphs) and missing edges (connector recall), plus
node-matching and label-grounding slips in the reasoner. Notably, the expanded benchmark
added items that *all* configurations miss (q59, q79, q90, q100 for single-shot), so it
is more discriminating than the original 45-question set, in which single-shot erred only
on counting.

### 7.3 The fusion policy and the shipped-evaluation confound

Two findings are about the *system as shipped*, not the model. First, the fusion policy
`_should_use_visual_fallback` returns `True` unconditionally, so the "hybrid" is, on this
benchmark, a single-shot baseline with extra logging — confirmed by the 104/104 visual-
fallback selection. Second, the shipped evaluator reuses that same visual answer as the
"baseline", so the original `outputs/results_table.md` reported SchemaSense and baseline
as identical (44/45 each on the 45-question set) and could not distinguish them. Our
separated harness shows what that comparison hides: the graph path is real and
*measurably weaker* (80/104). A genuinely selective policy — e.g. prefer the graph answer
when the graph is non-empty, high-confidence, and internally consistent — is a small,
local change and is the most promising next experiment, but on current evidence it would
have to overcome a 41% graph-vs-visual disagreement rate (non-empty graphs) in which the
graph is usually the wrong one.

### 7.4 Cost/benefit and inspectability trade-off

The hybrid pays ~7× latency and 2.8× VLM calls for zero accuracy gain, buying only the
evidence trail. Whether that trail is worth the cost depends on the use case: for an
audited design review the per-answer graph and overlay may justify it on the ~59% of
questions where a graph exists; for throughput-bound batch QA the single-shot pass
dominates. We deliberately do **not** claim the system is "interpretable"; we claim it
emits *inspectable intermediate artifacts and a recorded provenance source*, and we
measured their coverage (100% provenance, 59% graph-backed) rather than asserting their
usefulness, which a human study would have to establish (Section 8).

---

## 8. Threats to Validity

- **Dataset size and authorship.** 104 questions over 15 diagrams, author-curated
  (45 original + 59 image-verified additions). Although the headline finding replicated
  across the 45- and 104-question sets, 15 diagrams is still narrow and the questions may
  encode the authors' expectations; results do not support claims of general accuracy or
  robustness. Per-type cells (e.g. specification, n=5) have wide intervals.
- **Self-judging.** The LLM judge for identification/connectivity/anomaly is the same
  model that answers. Reported accuracy on those 71 questions is optimistically biased; we
  mitigate by also reporting the 33 rule-graded (counting + specification) questions.
- **Model and decode dependence.** Results are for one quantised 8B model at
  `temperature = 0`. Greedy decoding in `llama.cpp` is near- but not fully deterministic,
  and a different model or quantisation could change every number.
- **Prompt dependence.** Spotter, connector, reasoner, and judge behaviour depend on
  hand-written prompts embedded in source; small prompt changes can move results.
- **Hardware dependence.** Latency is from a single unspecified machine and is indicative
  only; VLM-call counts are hardware-independent and are the more portable cost metric.
- **No symbol/edge ground truth.** Detection and connectivity quality are not rigorously
  measured; the empty-graph rate and a small manual audit are partial proxies.
- **Construct validity of "inspectability."** We measure proxies (provenance source,
  graph coverage), not whether a human can actually debug faster; a user study is future
  work.

---

## 9. Conclusion

On a small, controlled benchmark, a fully local multi-stage VLM pipeline answers
engineering-diagram questions about as accurately as a single-shot full-image pass while
additionally recording an inspectable evidence trail — detections, a typed graph, and a
provenance record — for the diagrams whose notation matches its symbol vocabulary. The
study also shows the limits of the current design: on 6 of 15 diagrams the
controlled-vocabulary spotter yields an empty graph, the "hybrid" fusion policy is not
selective and reduces to the visual answer, and there is no symbol-level ground truth to
measure detection quality. These findings support the *feasibility* of provenance-aware
local diagram QA, not its superiority, robustness, or generality.

**Practical implications.** For confidential diagrams, an 8B local VLM already answers
many short questions; adding a graph/detection trail is cheap in VLM calls and yields
audit value precisely on the well-structured P&IDs where it succeeds.

**Future work.** (i) Make the fusion policy genuinely selective and measure whether a
correct graph answer can override an incorrect visual one; (ii) annotate symbol and edge
ground truth (Section 5.4 protocol) to report detection/connectivity precision/recall;
(iii) run the no-tiling, no-connector, tile-size, and prompt-variant ablations; (iv)
add an OCR-assisted baseline and a non-self judge; (v) enlarge and externally source the
benchmark; (vi) a human study of the inspectability claim.

---

## References

- Bai, J., et al. (2023). *Qwen-VL: A Versatile Vision-Language Model for Understanding,
  Localization, Text Reading, and Beyond.* arXiv.
- Bai, S., et al. (2025). *Qwen2.5-VL Technical Report.* arXiv.
- Dettmers, T., Lewis, M., Belkada, Y., Zettlemoyer, L. (2022). *LLM.int8(): 8-bit Matrix
  Multiplication for Transformers at Scale.* NeurIPS.
- Doshi-Velez, F., Kim, B. (2017). *Towards A Rigorous Science of Interpretable Machine
  Learning.* arXiv.
- Frantar, E., Ashkboos, S., Hoefler, T., Alistarh, D. (2023). *GPTQ: Accurate Post-
  Training Quantization for Generative Pre-trained Transformers.* ICLR.
- Gebru, T., et al. (2021). *Datasheets for Datasets.* Communications of the ACM.
- Gerganov, G., et al. (2023). *llama.cpp: LLM inference in C/C++.* Open-source software.
- Gupta, T., Kembhavi, A. (2023). *Visual Programming: Compositional Visual Reasoning
  without Training.* CVPR.
- Hudson, D. A., Manning, C. D. (2019). *GQA: A New Dataset for Real-World Visual
  Reasoning and Compositional Question Answering.* CVPR.
- Johnson, J., et al. (2015). *Image Retrieval using Scene Graphs.* CVPR.
- Kafle, K., Price, B., Cohen, S., Kanan, C. (2018). *DVQA: Understanding Data
  Visualizations via Question Answering.* CVPR.
- Kahou, S. E., et al. (2018). *FigureQA: An Annotated Figure Dataset for Visual
  Reasoning.* ICLR Workshop.
- Kembhavi, A., et al. (2016). *A Diagram Is Worth A Dozen Images.* ECCV.
- Kim, G., et al. (2022). *OCR-free Document Understanding Transformer (Donut).* ECCV.
- Lee, K., et al. (2023). *Pix2Struct: Screenshot Parsing as Pretraining for Visual
  Language Understanding.* ICML.
- Li, Y., et al. (2023). *Evaluating Object Hallucination in Large Vision-Language Models
  (POPE).* EMNLP.
- Mani, S., et al. (2020). *Automatic Digitization of Engineering Diagrams using Deep
  Learning and Graph Search.* CVPR Workshops.
- Masry, A., et al. (2022). *ChartQA: A Benchmark for Question Answering about Charts with
  Visual and Logical Reasoning.* ACL Findings.
- Mathew, M., Karatzas, D., Jawahar, C. V. (2021). *DocVQA: A Dataset for VQA on Document
  Images.* WACV.
- Mathew, M., et al. (2022). *InfographicVQA.* WACV.
- Mitchell, M., et al. (2019). *Model Cards for Model Reporting.* FAT*.
- Paliwal, S., et al. (2021). *Digitize-PID: Automatic Digitization of Piping and
  Instrumentation Diagrams.* PAKDD / Trends and Applications in Knowledge Discovery.
- Rahul, R., et al. (2019). *Automatic Information Extraction from Piping and
  Instrumentation Diagrams.* ICPRAM / arXiv.
- Rudin, C. (2019). *Stop Explaining Black Box Machine Learning Models for High Stakes
  Decisions and Use Interpretable Models Instead.* Nature Machine Intelligence.
- Surís, D., Menon, S., Vondrick, C. (2023). *ViperGPT: Visual Inference via Python
  Execution for Reasoning.* ICCV.
- Wang, P., et al. (2024). *Qwen2-VL: Enhancing Vision-Language Model's Perception of the
  World at Any Resolution.* arXiv.
- Xu, D., Zhu, Y., Choy, C. B., Fei-Fei, L. (2017). *Scene Graph Generation by Iterative
  Message Passing.* CVPR.
- Yang, J., et al. (2023a). *Set-of-Mark Prompting Unleashes Extraordinary Visual
  Grounding in GPT-4V.* arXiv.
- Yang, Z., et al. (2023b). *MM-ReAct: Prompting ChatGPT for Multimodal Reasoning and
  Action.* arXiv.
- Yao, S., et al. (2023). *ReAct: Synergizing Reasoning and Acting in Language Models.*
  ICLR.
- Yi, K., et al. (2018). *Neural-Symbolic VQA: Disentangling Reasoning from Vision and
  Language Understanding.* NeurIPS.

*Citation discipline:* every reference above is used in Section 2 to support a specific
claim. Bibliographic details are given to author/title/venue/year granularity; please
verify exact pages/identifiers against the original sources before camera-ready, as this
draft does not include DOIs.

---

## Appendix A. Prompts (locations and structure)

Prompts are embedded in source. Verbatim text can be read at:

- **A.1 Spotter prompt** — `src/agents/spotter.py:_build_prompt`. Structure: role line;
  the canonical symbol list (JSON); an exact output schema; a bounding-box coordinate
  contract (0–1000 normalised, tight to the symbol body, exclude labels/lines); and
  negative instructions (no duplicates, return `[]` if nothing canonical).
- **A.2 Connector prompt** — `src/agents/connector.py:_connection_prompt`. Structure: the
  ★-marked target node; a numbered list of candidate nodes; the question "which numbered
  components are directly connected by a pipe/wire/line?"; an exact JSON schema
  (`connected_to`, `connection_types`).
- **A.3 Reasoner prompts** — `src/agents/reasoner.py:_ask_graph_only` and
  `_ask_visual_lookup`. Structure: the compact text graph; the question; and a branch to
  either answer or request a visual lookup, with a JSON schema.
- **A.4 Baseline / verifier prompt** — `src/baseline.py:baseline_answer`. Structure:
  "expert process engineer", the question, and a `{answer, confidence}` JSON schema, with
  an answer-only fallback.
- **A.5 Judge prompt** — `eval.py:_llm_grade`. Structure: grade a predicted vs gold short
  answer, reply YES/NO, treat synonyms/abbreviations as correct.

## Appendix B. Algorithms

**Algorithm 1 — Symbol spotting and de-duplication** (`spotter.spot_symbols`)
```
input: tile image t
prompt model with canonical vocabulary -> raw JSON detections
for each item: normalise type (alias map); drop if confidence < 0.3;
               normalise bbox to percent (accept 0-1 / 0-100 / 0-1000); drop tiny boxes
refine subset of types with OpenCV contour/Hough-circle search
de-duplicate same-type boxes by IoU (keep higher quality)
if empty and image has structure: re-prompt once
return detections
```

**Algorithm 2 — Graph construction** (`connector.build_graph`)
```
input: image I, detections D
add one node per detection (type, label, abs bbox, confidence)
for each target node v:
    W <- expand(bbox(v), 0.6)
    C <- {u != v : bbox(u) intersects W}
    if C empty: continue
    crop <- annotate(I[W], target=v(★), candidates=numbered C)
    r <- ask_vlm_json(connection_prompt(v, C), crop)
    for (local_id, type) in parse(r): add_edge(v, C[local_id], type)
return graph (+ queries attempted/failed, warnings)
```

**Algorithm 3 — Final-answer selection** (`orchestrator._hybrid_answer`)
```
input: graph answer a_g, image, question, type
if not use_hybrid: return a_g
a_v <- baseline_answer(image, question)        # == single_shot
# current policy: should_use_visual is always True
if a_v.answer in {"", "unknown", "none"} and a_g.answer: final <- a_g
else: final <- a_v
record provenance{final_answer_source, graph_weak, reason}
return final, a_v, provenance
```

## Appendix C. Dataset schema

```json
{"id": "q01", "diagram": "1.png",
 "question": "How many numbered water sampling locations are shown?",
 "answer": "2", "type": "counting", "difficulty": "easy"}
```
