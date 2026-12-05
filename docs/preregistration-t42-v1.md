# Pre-registration addendum t42-v1: transfer to an unseen title (FROZEN)

Status: approved by Mandar and frozen 2026-11-17, git tag `prereg-t42-v1` (the tag points to
the commit that holds this file). No Title 42 item is final and no model
has seen a Title 42 item before the tag. `prereg-v0` and `prereg-ext-v1` are not changed;
their verdicts are reported as registered.

## Why, and what was known when this was written

- Known: the M3 results for 47 of 51 jobs (Falcon-H1 7B pending), the first M4 report, and
  the extension size curves. No model has been run on any Title 42 item.
- Reason (Mandar, 2026-11-17): every test item comes from Titles 15, 18, and 29 and from
  templates. A test on an area of law the models never saw shows whether the size curve and
  the knee hold outside the training titles. arXiv target moved to 2026-12-08 for this.
- Title choice: Title 42 (The Public Health and Welfare). Title 26 was rejected: 34 training
  T5 kind A items (abstain) came from 22 Title 26 sections, so the models were trained to
  refuse topics there. Title 42 gave no training item; it gave 22 dev T5 A items (20
  sections), which are excluded below. Title 16 was rejected for low yield (T3 10, T5 B 4).
- Everything here is exploratory. No result changes H1 to H4 or E1 to E4.

## Design: evaluation only

- No training, no new adapters, no tuning. The 51 M3 adapters (17 models, seeds 0, 1, 2) are
  scored as they are, with the frozen agent loop, tools, decoding, scoring.py, and the
  registered OOM and failure rules (prereg-v0 section 8).
- Corpus for these runs: Titles 15, 18, 29, and 42, OLRC USLM XML release point 119-136 (the
  same archive as the main corpus; 17 U.S.C. 105(a), OLRC permission T01). One search
  index over all four titles, built with scripts/retriever.py and the main settings.
  Title 42 section table: build_sections.py --drop-duplicates, 8,482 rows, 6,673 active,
  sha256 f80f0c9b2e17250bd4d268acc3c33bd384c272fbc3f7410e755b738f377e5b24.
- System prompt: the one change to the model input. "Titles 15, 18 and 29" becomes
  "Titles 15, 18, 29 and 42"; nothing else in the prompt or the tool specs changes. Without
  it the prompt states that the corpus lacks Title 42, and a model that follows it should
  abstain.
- Control run, to separate the prompt and corpus change from the new title: the main test
  set (eval/test_manifest_v0.json, T2 to T5) with the four-title corpus and the new prompt,
  seed 0 adapter of each of the 17 models.

## Items (test only; all built after the tag)

All Title 42 chapters are test units. Generators, templates, slot extractor, and seed
(20261106) are the main ones; test items draw from all templates, held-out ones included.

| Type | Source | Expected count (dry run, before hand-check) |
|---|---|---|
| T2 | gen_t2 | 140 |
| T3 | gen_t3_compare with scope "title" (pairs of Title 42 sections in any two chapters; use cap 3, as registered), plus gen_t3_ref | 36 (32 sections; 31 fine, 5 prison) |
| T4 | gen_t4 (3) plus 40 items drafted from Title 42 text by Claude (claude-opus-5-5), checked by scripts/check_t4_hand.py; about half where the exception applies, from at least 10 chapters | about 43 |
| T5 B | gen_t5b | 19 |
| T5 A | the 46 main-test T5 A items, unchanged | at most 46 |

- Exclusions, before any model run: any item whose required or read_first section is one
  of the 20 Title 42 sections behind a dev T5 A item; drop_v0.json; any T5 A item for which
  the four-title search shows a Title 42 section with a similar heading in the top 5 (the
  registered gen_t5a rule, word Jaccard >= 0.5).
- Distractor tags (T2): scripts/tag_distractors.py with the four-title index.
- T3 scope change: within one chapter gave 19 items over 4 chapters; across chapters, use
  cap 3, gives 36 (caps 4 and 5 give 47 and 58 but reuse the same 32 sections, so cap 3
  stays). Cross-chapter pairs are still two sections of the same title with the same slot;
  the gold is the larger value.
- T4 drafting by Claude repeats the main-study overlap: claude-opus-5-5 is not scored on
  Title 42 T4.

## Gates and checks (before the manifest is frozen)

1. Oracle on every item through the real tools and scorer: 100%.
2. Floor (a) (BM25 top-1 with the slot extractor) on every item; reported, no threshold.
3. Leakage: rule 3 (training tool results from a Title 42 section) must be 0; rule 4
   13-gram report written and read.
4. Hand-check: claude-fable-5-1 pre-screens every T2, T3, T4, and T5 B item (approved
   2026-11-17). Mandar checks every item it marks SUSPECT and a random 10 of the items it
   marks GOOD. Items Mandar confirms as wrong are removed; the error rate on the GOOD
   sample is reported. T5 A items were hand-checked in the main study.
5. Freeze: eval/test_manifest_t42_v1.json (scripts/freeze_manifest.py), hash recorded in
   docs/decisions.md before any adapter, floor (b), or ceiling run on Title 42 items.
   After that no item is removed except by a logged deviation.

If T3 has fewer than 30 items after the hand-check, T3 is reported descriptively and the
Title 42 score uses T2, T4, and T5 only (stated beside every number).

## Anchors

- Floor (b): Falcon-H1-3B and MobileLLM-R1-950M base, no retrieval, as registered.
- Ceiling: gpt-6.1-sol given the gold sections, as registered (paid; approved 2026-11-17).

## Analysis (exploratory, registered)

Definitions as in docs/decisions.md "M4 analysis script" (score = equal-weight mean of
T2, T3, T4, T5 success_recovered, T5 = A and B pooled; paired cluster bootstrap, 2,000
draws, seed 0; T5 A items are their own clusters). Cluster unit for Title 42 items: the
chapter; a cross-chapter T3 item belongs to the cluster of its first required section's
chapter. Majority of labs = at least 3 of 5.

- X1, transfer: per model, R = Title 42 score / main test score (registered runs), seeds
  paired by seed number, the two item sets resampled independently. Transfer holds for a
  model if the lower 95% bound of R is 0.90 or more (the tau of the knee rule). Report per
  model and the count per family.
- X1c, control: per model, seed 0, main test with the four-title corpus and new prompt vs
  the registered seed 0 run (paired items). Reported beside X1; if the control ratio's 95%
  interval excludes 1, X1 is read with that shift stated.
- X2, size order: Spearman rank correlation of the 17 model scores, main vs Title 42, with
  a bootstrap 95% interval; and per family whether score rises with size on Title 42.
- X3, knee: the tau rule per family on Title 42 (Falcon-H1 against 7B and against 3B), set
  beside the main-test knee. "Knee holds" for a family if it falls at the same size.
  Supported if it holds in a majority of labs.
- X4, curve shape: E1 (a) and (b) on Title 42 scores.
- X5, types: per type success for every model; whether T4 is the lowest type, as on the
  main test, in a majority of labs; held-out template gap.
- X6, retrieval: share of T2 to T4 items where a gold section appears in any search result,
  and where the first search returns a Title 42 section.
- Floors and ceiling reported beside every model. Over-abstention on T2 to T4 reported.

## Cost and order

- Scoring: about 285 items (140 + 36 + 43 + 19 + 46) x 51 jobs, about 30 GPU-hours; control 17 jobs, about 15
  GPU-hours; floors and the index under 2 GPU-hours. About 47 GPU-hours (about $51 at $1.09
  per hour). Runs start after Falcon-H1 7B finishes the M3 sweep.
- Order: tag -> build and gates -> judge -> Mandar's check -> manifest freeze -> floors,
  ceiling, control, 51 Title 42 jobs -> analysis.
