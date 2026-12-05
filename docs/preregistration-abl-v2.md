# Pre-registration addendum abl-v2: more ablations for the unattended week (FROZEN)

Status: frozen 2026-11-21, approved by Mandar the same day. Git tag `prereg-abl-v2` points to
the commit that holds this file and sets V2_FROZEN = True in scripts/abl_runner.py.
No abl-v2 job has run before the tag. `prereg-abl-v1` is not changed; its jobs run first.

## Why, and what was known when this was written

- Known: everything listed in abl-v1, plus the first abl-v1 job running (A5, MobileLLM-R1
  140M, first items only; no abl-v1 result has been scored).
- Reason (Mandar, 2026-11-21): about 90 GPU-hours remain after abl-v1 before the instance
  is deleted on 2026-11-29. The jobs below fill them in priority order.
- P2 is not on the skeleton ablation list; it tests the post hoc paging finding and is logged
  in docs/deviations.md. The other blocks extend listed ablations (A1, A4) or add seeds.
- Everything here is exploratory.

## Blocks, in run order (lower blocks run only if time is left)

| Priority | ID | What | Models | Seeds |
|---|---|---|---|---|
| 1 | P2 | Train on multi-page trajectories (below); score the main test, T1, and Title 42 | Falcon-H1 1.5B, Qwen2.5 3B | 0, 1, 2 |
| 2 | A1-Q3B | Data size: the 2,000 and 4,000 subsets, as in A1 | Qwen2.5 3B | 0, 1, 2 |
| 3 | A4 seeds | LoRA r 4, r 64, and full fine-tuning, as in A4 (full fine-tuning keeps the lr chosen in abl-v1) | MobileLLM-R1 140M, Falcon-H1 1.5B | 1, 2 |
| 4 | Eval seeds | A3, A5, A6, P1 as in abl-v1, with the seed 1 and 2 M3 adapters | as in abl-v1 | 1, 2 |

Everything not named stays as in abl-v1 (recipe, lr of the reference model, micro-batch,
test sets, scoring). Qwen2.5 3B uses micro-batch 1, as in M3.

## P2: multi-page trajectories

- The oracle reads page k > 1 directly, because it knows where the gold value is; the training
  data never shows reading page 1, not finding the value, and reading on. scripts/build_paging.py
  rewrites every such trajectory to read pages 1 to k in order, when the result stays within
  the step limit of 8 (it did for all of them). Each rewritten trajectory ran through the real
  environment with train-only search and passed success_recovered and success_strict.
- 264 of 8,435 train trajectories are rewritten; each gets 3 more copies (item IDs `<id>#p1` to
  `#p3`). The other 8,171 examples are byte-identical to train v1.
- The 8,000 subset becomes 8,765 examples, 1,020 of them (11.6%) reading a later page (v1: 255,
  3.2%). The number of examples therefore also changes (+9.6%); this is part of the intervention.
- Files (on HF, not in git): finetune/train_p2.jsonl sha256
  8a33fae5849e75e26b8c0bacf80f82621ece07b60bec1720862881b8a2afb8ac; items/train_subsets_p2.json
  sha256 9278eeee940ca4388eb347b215211e0e39e747cbc44127a1ffd1623028ed44da. The runner refuses
  other files. Dev examples for early stopping are unchanged (dev_v0).
- Longest rewritten example: 7,973 tokens (Falcon-H1 tokenizer), within the 16,384 budget.

## Measures and analysis (as abl-v1)

- Paired ratio arm / reference, 95% cluster bootstrap, seeds paired. P2 reference: the M3
  adapters of the same model and seed, on the main test and on Title 42 (registered Title 42
  runs).
- P2 primary reading: Title 42 T2 and T3 success on items whose answer is on a later page
  (the post hoc page split), P2 against reference; and the share of read_section calls for
  page 2 or later. Main-test score is reported to show what P2 costs or gains there.
- A1-Q3B: joins A1 (three sizes: MobileLLM-R1 140M, Falcon-H1 1.5B, Qwen2.5 3B).
- A4 and eval seeds: the abl-v1 comparisons, now with three seeds.

## Running

- Unattended: scripts/abl_unattended.sh (runner with --v2 --keep-going): a failed job is logged
  in results/abl/failed.jsonl and the queue goes on; one retry pass at the end.
- Estimate: P2 ~25, A1-Q3B ~15, A4 seeds ~28, eval seeds ~40 GPU-hours.
