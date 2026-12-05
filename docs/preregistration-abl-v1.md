# Pre-registration addendum abl-v1: ablations (FROZEN)

Status: approved by Mandar and frozen 2026-11-21, git tag `prereg-abl-v1` (the tag points to
the commit that holds this file). No ablation arm has run before the tag.
`prereg-v0`, `prereg-ext-v1`, and `prereg-t42-v1` are not changed.

## Why, and what was known when this was written

- Known: all registered (M4), extension, and Title 42 results, including the post hoc paging
  finding (docs/decisions.md, 2026-11-21) and the invalid-call shares of the seed 0 runs.
- Reason (Mandar, 2026-11-21): the paper needs the ablations listed in
  docs/paper-skeleton-v0.md. All are run here: A1 to A6 and A9. A7 and A8 are already
  reported (held-out templates; 7B models in the extension).
- One test is not on that list: P1, page size. It follows from the post hoc paging finding
  and is logged in docs/deviations.md. Its result is post hoc and labelled so.
- Everything here is exploratory. No result changes H1 to H4, E1 to E4, or X1 to X6.

## Fixed parts

- Test set: the frozen main test (eval/test_manifest_v0.json): T2 to T5 agent runs, and T1
  for arms that train a new model. P1 uses the frozen Title 42 items instead
  (eval/test_manifest_t42_v1.json).
- Everything not named in an arm stays as registered: train v1, the 8,000 subset, LoRA r 16
  (alpha 32) on the registered targets, AdamW, batch 8, max 5 epochs with patience 1 on dev,
  greedy decoding, step limit 8, page size 4,000 characters, hybrid retriever (BM25 + bge-base,
  RRF, top 5), the system prompt, schemas v0.1, scoring.py, and the OOM and failure rules.
- Models: M = MobileLLM-R1 140M (smallest) and F = Falcon-H1 1.5B Instruct (the registered
  Falcon-H1 knee), as the skeleton asks ("smallest, near knee"). A3 adds Falcon-H1 3B, so
  it has 3 sizes. P1 uses Falcon-H1 1.5B, Falcon-H1 3B, and Qwen2.5 3B.
- Reference arm: the registered M3 adapter of the same model and seed, scored on the same
  test set. Eval-only arms reuse the seed 0 adapter.
- New checkpoints get a learning rate by the registered rule: lowest dev loss on the 2,000
  subset, seed 0, over {1e-4, 2e-4, 5e-4} (LoRA) or {1e-5, 2e-5, 5e-5} (full fine-tuning).

## Arms

| ID | Arm | Models | Seeds | What changes |
|---|---|---|---|---|
| A1 | Data size | M, F | 0, 1, 2 | Train on the nested 2,000 and 4,000 subsets (reference: 8,000). Same lr and epoch cap. |
| A2 | Initialization | M, F | 0, 1, 2 | Train the base checkpoint (MobileLLM-R1-140M-base; Falcon-H1-1.5B-Base) instead of the post-trained one. lr by the rule above. |
| A3 | Retriever | M, F, Falcon-H1 3B | 0 | Eval only. (a) BM25 only, top 5. (b) Gold evidence: every search returns the item's required gold sections first, then fused hits to fill 5; items with no gold section get the fused result. |
| A4 | LoRA rank and full fine-tuning | M, F | 0 | LoRA r 4 (alpha 8) and r 64 (alpha 128), lr of the reference; full fine-tuning with lr by the rule above. |
| A5 | Constrained decoding | M, F | 0 | Eval only. Each step is decoded under a JSON schema for one tool call (lm-format-enforcer 0.11.3). The schema allows each tool's name and argument keys and types; it cannot check section IDs. |
| A6 | Step limit | M, F | 0 | Eval only. Step limit 4 and 12. |
| A9 | Width vs depth | Falcon-H1 1.5B-Deep Instruct | 0, 1, 2 | Same recipe; lr by the rule above. Reference: Falcon-H1 1.5B Instruct, same seeds. |
| P1 | Page size (post hoc) | Falcon-H1 1.5B, 3B; Qwen2.5 3B | 0 | Eval only, Title 42 items and corpus. Page size 16,000 characters. Reference: the registered Title 42 run of the same adapter. |

Details fixed now:
- A2 base checkpoints have no chat template. They use the tokenizer and chat template of their
  post-trained sibling at its pinned revision. When the sibling's pad token is outside the
  base vocabulary (Falcon-H1: id 65,536 of 65,536), padding uses the end-of-sequence token.
  Padding is masked from attention and loss, so this does not change any gradient. The chat
  markers are untrained rows in a base model's embedding; LoRA does not train embeddings.
  This is part of what A2 measures, not a fix.
- A4 full fine-tuning loads the weights in float32 and computes in bfloat16 autocast.
- A5 log bound: for every seed 0 run of the 17 models, the share of failed items with at least
  one call that failed to parse or broke the tool schema. This bounds what format
  constraints could add. It is computed from logs and costs no GPU time.
- A6: an item that hits the context budget before the step limit fails, as registered.

## Measures and analysis

- For each arm and model: score (equal-weight mean of success_recovered over T2 to T5),
  per-type success, citation support, and the reported-only metrics, as in M4.
- Comparison: the paired ratio arm score / reference score, with a 95% cluster bootstrap
  over split units (2,000 draws, seed 0, the same unit draws for both arms; seeds paired
  where both arms have them). An arm differs from its reference if the interval excludes 1.
  Per-type differences are reported with the same bootstrap.
- A1: also the ratio 2,000 / 8,000 per model, and whether the F ratio is above the M ratio
  (does the larger model need less data?). Reported as a difference with its interval.
- A3: report search success (some search returns a gold section) beside the score, and the
  paraphrased T2 subset apart, as in M4.
- P1: Title 42 T2 and T3 success split by answer page under the registered 4,000-character
  pages (scripts/t42_analysis.py answer_page), arm against reference.
- No multiple-comparison correction; all results are exploratory.

## Order and budget

- Order: eval-only arms first (A5 smoke on 3 items, then A3, A5, A6, P1), then the lr sweeps,
  then the training arms (A1, A2, A4, A9).
- Estimate from M3 GPU-hours: about 95 to 100 GPU-hours on one A100 80GB, about $105 at
  $1.09 per hour; about 4 days. The runner logs measured hours.
- Outputs: results/abl/runs.jsonl and table.md (git); adapters and logs on HF; analysis in
  results/abl/summary.json and report.md.
