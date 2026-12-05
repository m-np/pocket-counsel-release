# Models (T02)

Checked 2026-11-02 from Hugging Face API, config.json, and model cards.
All 6 sizes loaded, generated, and took LoRA on the A100 on 2026-11-06 (`scripts/gpu_check.py`). Pinned commits: `MODEL_REVISIONS` in `scripts/adapters.py`. Total weights for the 6 sizes: about 16 GB.

## Model table

| Family | Size | Repo (post-trained) | Params (safetensors) | Context | Vocab | Tool calls in chat template | Access | Status |
|---|---|---|---|---|---|---|---|---|
| MobileLLM-R1 | 140M | facebook/MobileLLM-R1-140M | 140,248,512 | 32,768 (base: 4,096) | 128,256 | Yes (Llama-3 style template) | Gated; access granted 2026-11-02 | GPU checked 2026-11-06 |
| MobileLLM-R1 | 360M | facebook/MobileLLM-R1-360M | 359,431,168 | 32,768 (base: 4,096) | 128,256 | Yes (Llama-3 style template) | Gated; access granted 2026-11-02 | GPU checked 2026-11-06 |
| MobileLLM-R1 | 950M | facebook/MobileLLM-R1-950M | 949,685,760 | 32,768 (base: 4,096) | 128,256 | Yes (Llama-3 style template) | Gated; access granted 2026-11-02 | GPU checked 2026-11-06 |
| Falcon-H1 | 0.5B | tiiuae/Falcon-H1-0.5B-Instruct | 521,411,104 | 16,384 | 32,784 | Yes (`<tools>`, `<tool_call>`) | Open | GPU checked 2026-11-06 |
| Falcon-H1 | 1.5B | tiiuae/Falcon-H1-1.5B-Instruct | 1,554,863,488 | 131,072 | 65,537 | Yes (`<tool_call>`) | Open | GPU checked 2026-11-06 |
| Falcon-H1 | 3B | tiiuae/Falcon-H1-3B-Instruct | 3,149,392,384 | 131,072 | 65,537 | Yes (`<tools>`, `<tool_call>`) | Open | GPU checked 2026-11-06 |

Base repos also exist for every size (`-base` for MobileLLM-R1, `-Base` for Falcon-H1).
MobileLLM-R1 base repos: context 4,096, no chat template. All three MobileLLM-R1 sizes share one tokenizer (vocab 128,256).

## Facts per family

MobileLLM-R1 (Meta)
- Architecture: `Llama4ForCausalLM`, model_type `llama4_text`.
- License: FAIR Noncommercial Research License v1. Repo has a LICENSE file.
- Model card: trained for math, Python/C++ code, and science. "Not general-purpose chat models." No tool use mentioned.
- Serving: Transformers and vLLM (register `Llama4ForCausalLM` in the vLLM ModelRegistry). Configs built with transformers 4.55.0.

Falcon-H1 (TII)
- Architecture: `FalconH1ForCausalLM`, hybrid attention + Mamba.
- License: Falcon-LLM License (partly based on Apache 2.0, plus an Acceptable Use Policy). Link: https://falconllm.tii.ae/falcon-terms-and-conditions.html. The page lists several versions; which one covers Falcon-H1 is not stated on it.
- Repos have no LICENSE file.
- Serving: Transformers (card says latest or from source; config built with 4.52.0.dev0), vLLM >= 0.9.0, llama.cpp (GGUF).
- A 1.5B-Deep-Instruct variant exists (66 layers, hidden 1280). The plan uses the standard 1.5B (24 layers, hidden 2048).

## Open issues

1. Done 2026-11-02: new HF token; all 6 MobileLLM-R1 repos (post-trained and base) return 200.
2. Main runs use post-trained checkpoints; base checkpoints are ablation A2. MobileLLM-R1 base has a 4,096 context and no chat template, so A2 may not fit the agent loop for this family.
3. Common context budget. It must be the same for every model. Falcon-H1 0.5B caps it at 16k.
4. Falcon-H1 0.5B uses a different vocabulary (32,784) from 1.5B and 3B (65,537). Within the family, size is confounded with tokenizer. Note in limitations.
5. Done 2026-11-05 on CPU with 2-layer random-weight models: LoRA attaches and gradients reach only LoRA layers in both families. Targets: `q/k/v/o_proj`, `gate/up/down_proj`, plus `in_proj` (Falcon Mamba). PEFT 0.17.1 refuses `out_proj` and `conv1d` on Mamba models, so the Mamba output layer is not trained. Confirmed on real weights for all 6 sizes, 2026-11-06.
6. transformers 4.56.1 builds both `llama4_text` and `falcon_h1` from config (checked 2026-11-05). Confirmed on real weights for all 6 sizes, 2026-11-06.
7. MobileLLM-R1 FAIR NC terms: outputs and derivatives are limited to noncommercial research. Shared adapters must carry the same license. H4 (cost) is an analysis, not a commercial use, but keep the wording careful.
8. Falcon-H1 ran without the Mamba fast path, so its 6 to 9 tokens/s is not its best speed. See docs/decisions.md, T07 result.

## Extension models (2026-11-13, docs/preregistration-ext-v1.md)

Checked locally on the frozen stack (transformers 4.56.1): config loads, LoRA target names,
chat template prefix-stable on 1,029 train and dev examples (max 5,654 tokens). Not yet run
on a GPU (the extension gate does that). Parameters from the safetensors metadata.

| Lab | Repo | Params | License | Tool role in template | Tool definitions rendered |
|---|---|---|---|---|---|
| Hugging Face | HuggingFaceTB/SmolLM2-135M-Instruct | 134,515,008 | Apache 2.0 | yes (str) | no |
| Hugging Face | HuggingFaceTB/SmolLM2-360M-Instruct | 361,821,120 | Apache 2.0 | yes (str) | no |
| Hugging Face | HuggingFaceTB/SmolLM2-1.7B-Instruct | 1,711,376,384 | Apache 2.0 | yes (str) | no |
| Alibaba | Qwen/Qwen2.5-0.5B-Instruct | 494,032,768 | Apache 2.0 | yes (str) | yes |
| Alibaba | Qwen/Qwen2.5-1.5B-Instruct | 1,543,714,304 | Apache 2.0 | yes (str) | yes |
| Alibaba | Qwen/Qwen2.5-3B-Instruct | 3,085,938,688 | Qwen Research License (noncommercial) | yes (str) | yes |
| Alibaba | Qwen/Qwen2.5-7B-Instruct | 7,615,616,512 | Apache 2.0 | yes (str) | yes |
| Google | google/gemma-3-270m-it | 268,098,176 | Gemma terms (gated; accepted 2026-11-13) | no: tool result as user turn | no |
| Google | google/gemma-3-1b-it | 999,885,952 | Gemma terms (gated) | no: user turn | no |
| Google | google/gemma-3-4b-it | 3,880,263,168 text (4,300,079,472 total) | Gemma terms (gated) | no: user turn | no |
| TII | tiiuae/Falcon-H1-7B-Instruct | 7,585,654,880 | Falcon-LLM License | yes (str) | yes |

Template checks run on one size per family (SmolLM2 135M, Qwen2.5 0.5B, Gemma 3 270M and 4B,
Falcon-H1 7B); the gate covers every size.

## Ablation checkpoints (2026-11-21, docs/preregistration-abl-v1.md)

| Use | Repo | Revision | Notes |
|---|---|---|---|
| A2 base | facebook/MobileLLM-R1-140M-base | 27cb0e3b88e1 | Gated (manual approval), FAIR NC terms. No chat template: uses MobileLLM-R1-140M's tokenizer and template. |
| A2 base | tiiuae/Falcon-H1-1.5B-Base | 06d733026625 | Falcon-LLM License. No chat template: uses Falcon-H1-1.5B-Instruct's. The instruct tokenizer maps ids 227 to 229 (unused in base) to the chat markers and adds pad id 65,536, outside the base's 65,536-row embedding; padding uses end-of-sequence instead. |
| A9 depth | tiiuae/Falcon-H1-1.5B-Deep-Instruct | b6648636ddc9 | 66 layers, width 1,280 (Falcon-H1 1.5B: 24 layers, width 2,048). Own chat template. |

A5 constrained decoding (lm-format-enforcer 0.11.3): checked on CPU with the MobileLLM-R1 140M,
Falcon-H1 1.5B and Gemma 3 270M tokenizers. Every token of a valid call of each of the four
tools is allowed, end-of-sequence is allowed after a complete call, and an unknown tool name
is blocked. All 33,839 train and dev target calls validate against adapters.call_schema().

## Pretraining tokens (checked 2026-11-22, for paper section 3)

From the model cards and reports, not measured by us. "Per size: not stated" means the source
gives one figure for the family or series.

| Family | Per size | Source |
|---|---|---|
| MobileLLM-R1 | ~4.2T, resampled from ~2T high-quality tokens; tied to the 950M model in the paper, per size not stated | arXiv:2509.24945 |
| Falcon-H1 | 0.5B ~2.5T, 1.5B ~3T, 1.5B-Deep ~3T, 3B ~2.5T, 7B ~12T | arXiv:2507.22448, model table |
| SmolLM2 | 135M 2T, 360M 4T, 1.7B 11T | HF model cards; arXiv:2502.02737 (1.7B) |
| Gemma 3 | 270M 6T, 1B 2T, 4B 4T | Gemma 3 model card (ai.google.dev/gemma/docs/core/model_card_3) |
| Qwen2.5 | up to 18T for the series; per size not stated | arXiv:2412.15115 |
