# Pocket Counsel

Code for the paper *Pocket Counsel: How Small Can a Statute-Citing Agent Be?*
(Mandar Narendra Parab; arXiv link to be added).

The study asks how small a language model can be and still run an agentic retrieval loop over
US federal statutes: search the US Code, read sections, and answer with citations to the
sections it read, or abstain. Seventeen open models from 135M to 7.6B parameters are fine-tuned
with LoRA on the same programmatic trajectories and scored by deterministic checks.

**Research code and data, not legal advice.**

## Released artifacts

| What | Where |
|---|---|
| Code (this repository) | environment, item builders, checkers, training, evaluation, analysis, paper tables |
| Task suite, corpus, training trajectories | Hugging Face dataset [`Rzoro/legal-rag-suite`](https://huggingface.co/datasets/Rzoro/legal-rag-suite) |
| Fine-tuned adapters (17 base models, 3 seeds each) | Hugging Face models `Rzoro/pocket-counsel-<base model>-lora`, e.g. [`Rzoro/pocket-counsel-falcon-h1-1.5b-instruct-lora`](https://huggingface.co/Rzoro/pocket-counsel-falcon-h1-1.5b-instruct-lora) |

Each adapter repo carries its base model's license. The MobileLLM-R1 and Qwen2.5 3B adapters
are noncommercial and gated: accept the license on their Hugging Face page before downloading.

## Layout

| Path | What |
|---|---|
| `scripts/` | All code: corpus parser (`build_sections.py`), retriever (`retriever.py`), agent environment (`agent.py`), model adapters (`adapters.py`), item generators (`gen_items.py`, `gen_t1.py`, `gen_t42.py`), scoring (`scoring.py`, `score_run.py`), training (`train_lora.py`), evaluation (`eval_lora.py`), analysis (`m4_analysis.py`, `ext_analysis.py`, `t42_analysis.py`, `abl_analysis.py`), paper tables and figures |
| `tests/` | Tests for every checker, generator, and analysis step (`python -m pytest tests -q`) |
| `schemas/v0.1/` | JSON schemas for tools, answers, items, step logs, and results |
| `eval/` | Splits, templates, item drops, and the frozen test manifests with per-item SHA-256 hashes |
| `docs/` | Task-suite spec, pre-registrations (frozen before each run), deviations log, decisions log, model table |
| `results/` | Per-job scores and the summaries behind every table in the paper |
| `paper/` | LaTeX source of the paper |

## Setup

```
conda create -n pocket_counsel python=3.11 pip
conda activate pocket_counsel
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu   # or the CUDA build on a GPU machine
pip install -r requirements.txt
python -m pytest tests -q
```

## Data

Data is not in this repository. Point `PC_DATA` at an empty folder and fetch the release:

```
export PC_DATA=/path/to/pocket-counsel-data
python -I scripts/fetch_data.py fetch    # pinned revision; checks every file's SHA-256; unzips the XML
python -I scripts/fetch_data.py check    # re-check later
```

`data_manifest.json` pins the dataset revision and every file's hash.

## Reproduce the paper's tables

The tables are generated from the result files in `results/`:

```
cd paper && make tables && make preprint
```

## Evaluate an adapter

On a GPU machine, fetch an adapter and run it on the main test set:

```
python -I scripts/adapters_hub.py fetch-public tiiuae/Falcon-H1-1.5B-Instruct 0 adapters/falcon-h1-1.5b
python -I scripts/eval_lora.py tiiuae/Falcon-H1-1.5B-Instruct adapters/falcon-h1-1.5b/s0 \
    $PC_DATA/sections/sections_v0.jsonl $PC_DATA/index/bge-base-v0 runs/ 0 test $PC_DATA/items/test_t2_t5_v0.jsonl
python -I scripts/score_run.py $PC_DATA/sections/sections_v0.jsonl $PC_DATA/items/test_t2_t5_v0.jsonl runs/<run>.steps.jsonl runs/<run>.items.jsonl
```

See the docstrings of `eval_lora.py` and `score_run.py` for all options.

## Source and license

Code: MIT (`LICENSE`). Data: CC BY 4.0 (see the dataset card). Adapters: the base model's license.

Section text was downloaded from the United States Code website (https://uscode.house.gov/),
OLRC release point 119-136. It is not the official version of the law. The Office of the Law
Revision Counsel does not endorse this study and did not participate in it.
