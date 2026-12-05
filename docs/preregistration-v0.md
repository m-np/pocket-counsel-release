# Pre-registration (FROZEN)

This document is frozen. The source of its data is docs/decisions.md (2026-11-08).
The freeze date is 2026-11-09. The planned latest date was 2026-11-15.
Mandar set the open decisions on 2026-11-08.
The template is docs/task-suite-spec-v0.md.
This document is written in ASD-STE100 style.

```
PRE-REGISTRATION
Study title: Pocket Counsel: The Smallest Language Model That Can Reliably Search, Read, and Cite US Law
Author: Mandar (GitHub m-np)
Registration date (UTC): 2026-11-09T06:06:16Z
Git tag / commit: prereg-v0 (the tag points to the commit that holds this file)
SHA-256 (spec): 3f845442a9f72be7375ede384ecc6fb5a11f98943c74e69981b6497c90de2c64
SHA-256 (test manifest): 15ba85b7ce6694dba371453925d360bf88b6666c9f0bff89415a9daf8a1708dd
SHA-256 (checker code): 9aac524276ff61d15bf3971ad5a21de4b74fae470ef0d6e994c85ae6598a1f70
```

## 1. Question and hypotheses

Research question: What is the smallest language model that does agentic RAG reliably
on statutory text?

Objective: Find the knee of the curve across model sizes, for each capability.

### H1

H1: A knee exists. A saturating curve fits the score better than a log-linear curve.

- Score: The score is the mean success_recovered of T2, T3, T4, and T5. Each type has
  equal weight.
- Null: The log-linear curve fits as well as the saturating curve, or better.
- Rule: Fit the two curves to each family. Calculate the leave-one-size-out error.
  H1 is supported only if the saturating curve has the lower error in both families.
  In all other results, H1 is not supported.
- Limit: Each family has three sizes. This test is supporting evidence only. The
  primary knee test is the τ rule in section 7.

### H2

H2: A fine-tuned model of 3B parameters or fewer is reliable.

- Scope: Test two models only: Falcon-H1 3B and MobileLLM-R1 950M. These models are the
  largest models in the two families.
- Null: Neither of the two models is reliable.
- Rule: A model is reliable if it meets mark A and mark Y on each of T2, T3, T4, and T5.
  - Mark A: The lower 97.5% bound of success_recovered is 70% or more.
  - Mark Y: The upper 97.5% bound of the unsupported-claim rate is 10% or less.
  - If a model makes no claims on a type, the model meets mark Y on that type.
  - H2 is supported if at least one of the two models is reliable.
  - In all other results, H2 is not supported.
- Note: X is the score as a percentage of the frontier score. We report X. X does not
  decide H2, because the frontier score is partly memory. The closed-book probe gave
  85% to 91% on T2 to T4 (decisions.md, M1 steps 14 and 21).

### H3

H3: The knee is different for different capabilities. Format and routing saturate
first. Multi-hop answers and citation support saturate last.

- Measures:
  - T1 is format and routing.
  - T3 is multi-hop.
  - T4 is exceptions.
  - The unsupported-claim rate is citation support. For this rate, the knee uses
    1 minus the rate. Thus, a higher value is better.
- Null: The knee size is the same for all of these capabilities.
- Rule: Use the τ rule in section 7 to find the knee of each measure in each family.
  H3 is supported only if the T1 knee is at least one size smaller than the knee of
  T3, T4, and citation support, in both families.
  In all other results, H3 is not supported.

### H4 (exploratory)

H4: At the knee size, the cost for each solved task is lower than the cost of the
frontier API. This result changes with utilization.

- GPU price: $1.09 for each hour (Thunder A100). We did not check this price again at the freeze.
- Utilization: 10%, 50%, and 100%.
- Tokens: We measure the tokens from the runs.
- Frontier price: $2 for each 1M input tokens and $10 for each 1M output tokens.

## 2. Definition of "reliable"

The source is docs/reliable-definition-draft.md.

- Metric: The metric is success_recovered. We report success_strict next to it.
- Pass: A model must meet mark A and mark Y on each of T2, T3, T4, and T5. T1 is a
  diagnostic. T1 does not decide a pass.
- A: The lower bound of success_recovered must be 70% or more. H2 uses the 97.5% bound.
- Y: The upper bound of the unsupported-claim rate must be 10% or less. H2 uses the
  97.5% bound.
- τ (knee): The paired ratio compares a model to the largest fine-tuned model of the
  same family. The lower 95% bound of this ratio must be 0.90 or more (section 7).
- X: We report X in two ways: on all test items, and on the items that the frontier
  model fails closed-book.
- Interval rule: Use a cluster bootstrap over split units. Also resample over seeds.
- Date written: 2026-11-09

## 3. Data

- Corpus: The corpus is US Code Titles 15, 18, and 29, in OLRC USLM XML, release point
  119-136. This is not the official version. Titles 15 and 29 are non-positive law.
- License and source: The basis is 17 U.S.C. 105(a). OLRC confirmed by email on
  2026-11-03 that we can publish a dataset with section text (decisions.md, T01).
  The source is https://uscode.house.gov/
- Split units: The split unit is the chapter. Train has 208, dev has 25, and test has 56
  (eval/split_v0.json).
- Test items (eval/test_manifest_v0.json):
  - T1 has 200.
  - T2 has 119. T2 also has 68 paraphrased items. These items are a separate subset.
  - T3 has 107.
  - T4 has 89.
  - T5 has 96 (A 46, B 50).
- Dev items: T1 has 50, T2 has 78, T3 has 75, T4 has 35, and T5 has 91.
- Train items: Train has 8,151 gold trajectories. The nested subsets have 2,000, 4,000,
  and 8,000 items. We made them with train-only search (rule 3).
- Template hold-out: These templates occur in test only: T2 5 of 15, T3 3 of 13,
  T4 2 of 6, and T5 B 2 of 5. Train-only wordings do not occur in dev or test.
- Hand-check protocol: claude-fable-5-1 did a first check of all dev and test items.
  Mandar examined every SUSPECT item and a 20% sample of the GOOD test items.
- Hand-check result: The hand-check flagged 21 of 500 test items (4.2%). We removed
  these items. The 98 GOOD items had 0 errors. T1 was correct on 50 of 50
  (decisions.md, M1 steps 15 to 17).
- Leakage:
  - Rule 3: Training tool results have 0 test or dev sections.
  - Rule 4: The 13-gram report is $PC_DATA/items/leak_report_v0.txt.
  - Rule 5: The closed-book probe is in decisions.md, M1 step 13.
- Floor (a): Floor (a) is BM25 top-1 with the slot extractor (decisions.md, M1 step 11).
  - Scores: T2 no-distractor 0.82, T2 distractor 0.10, T3 0.00, T4 0.11, T5 A 0.52,
    T5 B 0.98, paraphrased 0.03.
  - Floor (a) fails on T2 and T5. We report the floor next to every model.
- Floor (b): Floor (b) is a base model with no retrieval and a plain answer
  (decisions.md, M1 step 19).
  - Falcon-H1-3B: T2 0.00, T3 0.09, T4 0.36, T5 A 0.85, T5 B 0.96.
  - MobileLLM-R1-950M: T2 0.08, T3 0.13, T4 0.10, T5 A 0.41, T5 B 0.48.
  - An answer of "unknown" always passes T5. Thus, read T5 together with over-abstention.
- Ceiling: The model is gpt-6.1-sol. The model receives the gold sections.
  Scores: T2 1.00, T2 paraphrased 1.00, T3 0.95, T4 0.90, T5 A 0.96, T5 B 1.00.

## 4. Agent environment

- Retriever: The retriever is BM25 and bge-base embeddings, with reciprocal rank fusion
  and top 5 ($PC_DATA/index/bge-base-v0).
- Tools: The tools are search, read_section, answer_with_citations, and abstain
  (schemas/v0.1).
- Limits:
  - The step limit is 8.
  - The page size is 4,000 characters.
  - The maximum number of new tokens in each step is 1,024.
  - The context budget is 16,384 tokens.
  - Output that is cut off becomes a marker in the history.
- Decoding: Small models use greedy decoding. The frontier model uses reasoning effort
  medium, with no temperature setting.
- Prompt version: This value is the SHA-256 of the system prompt and the tool definitions:
  5d3b92c1ea0a4272e770a47cd54b4732aead1771b3b5880ddfd6ee782c35b680

## 5. Models

- Families and sizes (docs/models.md, checked on 2026-11-06):
  - MobileLLM-R1: 140M, 360M, and 950M.
  - Falcon-H1 Instruct: 0.5B, 1.5B, and 3B.
  - The pinned commits are in scripts/adapters.py.
- Frontier: The primary frontier model is gpt-6.1-sol, with effort medium and the
  Responses API. It is the reference for H4 and for X. The model claude-opus-5-5 is an
  optional secondary model, for robustness only. Run dates: [per run].
- Fine-tuning:
  - Method: LoRA with r = 16. The targets are q, k, v, o, gate, up, and down. Falcon-H1
    also has the target in_proj.
  - Optimizer: AdamW.
  - Learning rate: Choose from 1e-4, 2e-4, and 5e-4 on dev. Use the 2,000 subset and
    one seed.
  - Epochs: The maximum is 5. Use early stopping on dev.
  - Batch size: The batch size is 8. This value is provisional, because padded batches
    crashed on Falcon-H1 in M1. Log any change.
  - Budget: This budget is the same for every size.
- Seeds: We use three seeds (0, 1, and 2).

## 6. Metrics

- Primary metric: success_recovered.
- Other metrics: success_strict, answer_correct, evidence recall and precision,
  unsupported-claim rate, wrong-citation rate, invalid-call rate, over-abstention,
  false-answer rate, mean steps, tokens, cost for each solved task, search bypass, and
  closed-book probe score.
- Check functions: The check functions are in scripts/scoring.py. The manifest has the
  hash of this file.

## 7. Analysis

- Knee (primary): The knee is the smallest size in a family that meets this rule: the
  lower 95% bound of its paired ratio to the largest fine-tuned model of that family
  is τ or more. Each bootstrap draw uses the same items for the two models. τ = 0.90.
- Secondary: Fit a saturating curve and a log-linear curve in log(size). Calculate the
  leave-one-size-out error. Fit each family separately. Report the curve-fit knee only
  if the saturating curve has the lower error.
- Intervals: Use a cluster bootstrap over split units. Also resample over seeds.
- Multiple comparisons: H2 uses 97.5% bounds, because H2 tests two models. The rule that
  all four types must pass needs no correction. All other analyses are exploratory
  and use 95% intervals.
- Per-type analysis: Use this analysis for H3.
- Held-out templates: Report in-template and held-out scores next to each other. Flag a
  held-out score that is more than 10 points lower.

## 8. Exclusions and stopping rules

- Infrastructure failure: Do the item again, a maximum of 3 times, after an
  out-of-memory error or an API error. After that, the item is a failed item.
- Timeout: A timeout is a failed item.
- Items: Do not remove an item for one model only.
- Runs: Do not remove a run because its score is low.
- Diverged training run: Do one more run. Log it in docs/deviations.md.
- Oracle failure: Correct the label or the checker before the sweep. Log it in
  docs/deviations.md.
- Floor failure (decided in M1 step 11): Report the floor next to every model. Claims
  about size must use the types that have a low floor.

## 9. Known limits (from the decisions log; confirmed by Mandar on 2026-11-08)

- The study has one jurisdiction and statutory text only.
- Titles 15 and 29 are non-positive law.
- A regex extractor makes the programmatic labels. The floor uses the same extractor.
- A model did the first check of the hand-check.
- Claude wrote the draft of some T4 dev and test items.
- Claude wrote the draft of the paraphrased T2 subjects.
- Do not score claude-opus-5-5 on these T4 items or paraphrased T2 subjects, or disclose
  the overlap.
- All T3 test items are prison-term comparisons.
- The Title 29 test items come mostly from one Act.
- The frontier model knows most answers from memory.
- The study has two model families and three sizes in each family.
- The study has few seeds.
- Floor (b) T5 scores measure refusal, not knowledge. Falcon-H1 3B says "unknown" on 99%
  of answerable T2 items and on 96% of T5 B items.

## 10. Deviation log

After the freeze, log all deviations in docs/deviations.md only.
