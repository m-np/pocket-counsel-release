# Pre-registration extension v1: more model families (FROZEN)

Status: approved by Mandar and frozen 2026-11-13, git tag `prereg-ext-v1` (the tag points to
the commit that holds this file). No extension run started before the tag. The original pre-registration (`prereg-v0`, docs/preregistration-v0.md) is not
changed. Its H1 to H4 verdicts are reported as registered (results/m4/report.md).

## Why, and what was known when this was written

- Known: the M3 results and the first M4 report (H1, H2, H3 not supported; Falcon knee 1.5B,
  no MobileLLM knee below 950M; large held-out-template gaps on T4).
- Reason (Mandar, 2026-11-13): three sizes per family is a weak curve test, and the two
  families cover different size ranges (140M to 950M, 0.5B to 3B). Add families and sizes up
  to about 7B. One family per lab, so no single lab decides a result (Mandar chose Gemma 3
  over Qwen3 to avoid two Qwen families).
- Therefore every extension result is a registered extension, reported apart from the
  registered H1 to H3, never as a replacement for them.

## Models

| Lab | Family | Sizes (parameters, safetensors) | License |
|---|---|---|---|
| Meta | MobileLLM-R1 (done) | 140M, 360M, 950M | FAIR Noncommercial Research |
| TII | Falcon-H1 Instruct | 0.5B, 1.5B, 3B (done); **7B** (7,585,654,880) | Falcon LLM |
| Hugging Face | **SmolLM2 Instruct** | 135M (134,515,008), 360M (361,821,120), 1.7B (1,711,376,384) | Apache 2.0 |
| Alibaba | **Qwen2.5 Instruct** | 0.5B (494,032,768), 1.5B (1,543,714,304), 3B (3,085,938,688), 7B (7,615,616,512) | Apache 2.0; 3B: Qwen Research |
| Google | **Gemma 3 IT** | 270M (268,098,176), 1B (999,885,952), 4B (3,880,263,168 text; 4,300,079,472 with the image encoder) | Gemma terms |

- Revisions are pinned in scripts/adapters.py (MODEL_REVISIONS, 2026-11-13).
- Size axis: parameters in the safetensors files; for Gemma 3 4B the text part only (the
  image encoder is never used).
- Checked before this draft, on the frozen stack (transformers 4.56.1): each model loads;
  all 7 LoRA target names exist (in_proj also for Falcon-H1); the chat template renders
  1,029 training and dev examples prefix-stable (train_lora.encode), at most 5,654 tokens.
- Rejected, with reason: Qwen3 (second Qwen family); Mistral (one usable size: Ministral 3
  needs a newer transformers, Ministral 8B is over 7B); OLMo 2, h2o-danube3, Llama 3.2 (two
  sizes); Granite 4.0, LFM2, Phi-4-mini (LoRA target names differ: a different recipe);
  Qwen3.5, Gemma 4, OLMo 3 (need a newer transformers).

## Recipe (unchanged unless listed)

- Same environment, test set (eval/test_manifest_v0.json), train v1, 8,000 subset, LoRA r 16,
  alpha 32, AdamW, batch 8 (token-weighted micro pieces), at most 5 epochs, patience 1,
  seeds 0, 1, 2, greedy decoding, scoring.py, T1 runner, 3 OOM retries then infra_failed.
- Learning rate: per model, from {1e-4, 2e-4, 5e-4}, lowest dev loss on the 2,000 subset,
  seed 0 (the registered rule).
- Falcon-H1 7B: trained with the Mamba kernels, scored on the naive path (decision A).
- Adaptations, each needed for a model to run at all, and none changing a model already run:
  1. Gemma 3's template has no tool role (it raises on one). Tool results go in a user
     turn as their JSON string, as in Google's Gemma 3 function-calling guide
     (adapters.tool_message_mode "user").
  2. Gemma 3 4B has an image encoder: LoRA goes on the language layers only (238 modules,
     0 in the image encoder; adapters.lora_targets).
  3. Gradient checkpointing (train_lora --grad-ckpt) where memory needs it. It changes
     memory, not the gradients (a CPU test shows the same adapter).
- Noted, not changed: SmolLM2 and Gemma 3 templates do not render the tool definitions, so
  these models see only the system prompt (each model uses its own template, as before).

## Order

1. Gate: 100 examples, every new model, micro 1; record peak memory. micro 2 if the gate
   peak leaves room (as in session A), else micro 1; --grad-ckpt only if micro 1 does not
   fit. A model that cannot train at micro 1 with --grad-ckpt is dropped and logged before
   any lr run.
2. lr sweep (scripts/m2_session.sh lr with SESSION_MODELS).
3. results/m3/plan_ext.json filled; scripts/m3_runner.py runs 33 jobs; rows go to
   results/m3/runs.jsonl beside the registered 18.
- Estimate: about 145 GPU-hours (about $160 at $1.09 per hour).

## Analysis (exploratory, registered)

Definitions as in docs/decisions.md "M4 analysis script" (score, bootstrap, bounds,
unsupported-claim rate, curve forms). Majority of labs = at least 3 of 5.

- E1, curve shape (extends H1):
  a. Per family with 3 or more sizes: leave-one-size-out error of saturating vs log-linear.
  b. Shared fit over all five families: y = 1 - exp(a_f + b x) vs y = a_f + b x, x = ln(params),
     a separate a_f per family, one b. Leave-one-size-out within each family (a family keeps
     at least 2 sizes), squared errors pooled over all held-out points.
  - Saturating supported if it has the lower error in (b) and in (a) for a majority of labs.
- E2, knee: the tau rule per family (tau 0.90, paired ratio to the family's largest size).
  For Falcon-H1, report the knee against 7B and, as registered, against 3B.
- E3, capability order (extends H3): T1 knee at least one size smaller than the knees of T3,
  T4, and citation support, in a majority of labs.
- E4, reliable at 3B or less (extends H2, exploratory): marks A and Y (97.5% bounds) per type
  for the new models of nominal 3B or less (SmolLM2 135M, 360M, 1.7B; Qwen2.5 0.5B, 1.5B, 3B;
  Gemma 3 270M, 1B). No family-wise claim. Registered H2 is unchanged.
- Held-out templates: as registered, for every model.
- Exclusions and stopping: as registered (section 8). No run is removed for a low score.
