# Pocket Counsel

Code for the paper *Pocket Counsel: How Small Can a Statute-Citing Agent Be?*
(Mandar Narendra Parab; see [Paper](#paper)).

The study asks how small a language model can be and still run an agentic retrieval loop over
US federal statutes: search the US Code, read sections, and answer with citations to the
sections it read, or abstain. Seventeen open models from 135M to 7.6B parameters are fine-tuned
with LoRA on the same programmatic trajectories and scored by deterministic checks.

**Research code and data, not legal advice.**

## Paper

**Pocket Counsel: How Small Can a Statute-Citing Agent Be?**
Mandar Narendra Parab. PDF: [pocket-counsel.pdf](pocket-counsel.pdf); the arXiv link follows once it is announced.
The LaTeX source is in `paper/`; rebuild the PDF with `cd paper && make tables && make preprint`.

> Legal users may need to run language models on their own hardware. No study says how small a model can be and still search, read, and cite statutes reliably. We fine-tune 17 models from five labs (135M to 7.6B parameters) with LoRA on the same programmatic trajectories, and test them as agents over US Code Titles 15, 18, and 29. The score levels off with size in all five families, and family matters as much as size. Most models from about 0.5B up meet our reliability bar on lookup and multi-hop questions. No model of any size meets it on exceptions: the best 3B models pass 56 to 61%, and a quarter to a third of their answers change with the training seed. A frontier agent with the same tools meets the bar on every type; on a graded scale, the best 3B models close 85 to 87% of the gap between their untrained version and that agent. Running a model locally is cheaper than the frontier API once the GPU is busy 16 to 31% of the time in four of five families, and 62% for Falcon-H1, which ran on a slower code path. On a US Code title not used in training, every model loses 19 to 40% of its score, mostly because agents rarely read past the first page of a long section. Ablations on two to three models find no evidence that the training recipe, decoding, or the retriever is the bottleneck. A small model can own search, citation, and abstention; exceptions and long sections need a larger model or a person.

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

To check your setup, run the same commands with `HuggingFaceTB/SmolLM2-360M-Instruct`, seed 0. It
takes about 2 hours on an RTX A6000 and should solve about 302 of the 479 items (63.0%). The
`recovered` column should be close to:

| T2 | T2 para | T3 | T4 | T5A | T5B |
|---|---|---|---|---|---|
| 0.82 | 0.03 | 0.92 | 0.19 | 1.00 | 0.82 |

A different GPU can change a few outputs. The `cost` column of `score_run.py` applies the frontier
API's token prices ($2 / $10 per 1M input / output tokens) to the run. For a local model it is not
what the run cost you.

## Source and license

Code: MIT (`LICENSE`). Data: CC BY 4.0 (see the dataset card). Adapters: the base model's license.

Section text was downloaded from the United States Code website (https://uscode.house.gov/),
OLRC release point 119-136. It is not the official version of the law. The Office of the Law
Revision Counsel does not endorse this study and did not participate in it.
