# SchemaSense

Answers questions about engineering diagrams on your own computer, and shows its evidence: the symbols it saw, how it connected them and where the answer came from.

**[Read the project report](https://nawfel-9.github.io/SchemaScence/)** · [Lire le rapport en français](https://nawfel-9.github.io/SchemaScence/fr/)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/preview-dark.png">
  <img src="docs/preview-light.png" alt="A pressure control diagram, the symbols found in it, their graph and the answer to a question">
</picture>

From a drawing to an answer that can be checked.

## Results

104 questions about 15 diagrams, with Qwen3-VL 8B:

| Configuration | Correct | Time per question |
|---|---|---|
| One question about the whole picture | **97** | 0.9 s |
| Graph of symbols only | 80 | 3.5 s |
| Complete system | **97** | 9.0 s |

The graph does not make the answers better. It makes them easier to check. Times exclude building the graph, which is saved after the first question about a drawing.

![Answer card of the web interface](docs/img/2.png)

## Quick start

You need Python 3.11, [llama.cpp](https://github.com/ggml-org/llama.cpp) and the [Qwen3-VL 8B files](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF) in `models/qwen3-vl-8b-q8/`.

```powershell
git clone https://github.com/Nawfel-9/SchemaScence
cd SchemaScence
pip install -r requirements.txt

# first window: the model
llama-server -m models/qwen3-vl-8b-q8/Qwen3VL-8B-Instruct-Q8_0.gguf --mmproj models/qwen3-vl-8b-q8/mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf --host 127.0.0.1 --port 8080 --ctx-size 8192 --n-gpu-layers 999

# second window: the application, at http://127.0.0.1:7860
python src/api_server.py
```

The [installation guide](https://nawfel-9.github.io/SchemaScence/guide/install/) gives more details.

## Structure

| Path | Content |
|---|---|
| `src/agents/` | cutting the drawing, finding symbols, connecting them, answering |
| `src/orchestrator.py` | order of the steps and choice of the answer |
| `src/api_server.py`, `web/demo/` | web interface |
| `data/` | the 15 diagrams and 104 questions |
| `experiments/`, `eval.py` | measurements |
| `tests/` | run with `python -m unittest discover` |

## Documentation

- **[Project report](https://nawfel-9.github.io/SchemaScence/)**, in English and [French](https://nawfel-9.github.io/SchemaScence/fr/): method, figures, measured results and limits.
- Research paper: [English](docs/research_paper_en.pdf), [French](docs/research_paper_fr.pdf).
- [Project report as PDF](docs/schemasense_rapport.pdf) and presentation ([English](https://nawfel-9.github.io/SchemaScence/presentation/), [French](https://nawfel-9.github.io/SchemaScence/presentation/fr/)).
- [Architecture of the code](docs/ARCHITECTURE.md) and [how to repeat the experiments](experiments/README.md).

## Authors

[Naoufal El Khamkhoumi](https://github.com/Nawfel-9), [Abdellah Baqua](https://github.com/AbdellahBaqua), Hachim Bouabdillah.
