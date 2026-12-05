# Definition of "reliable" (FINAL)

First draft: 2026-11-06. Status: final, frozen with the pre-registration on 2026-11-09 (tag prereg-v0).
Drafted with an AI assistant from decisions in docs/decisions.md.

## 1. Definition

A model is reliable at agentic RAG over statutory text if, on held-out questions, it
finds the governing sections with the given tools, reads them, and gives a correct,
fully cited answer, or abstains when the corpus cannot answer, on every capability
from single lookup to citation under distraction, without making unsupported claims.

## 2. How it is measured

- Decision metric: `success_recovered`.
- An item passes if, within the step limit, the final answer is correct, all gold
  evidence is cited, no claim is unsupported, and every cited section was read. For
  an unanswerable item, the final call must be `abstain`.
- Invalid calls the model corrects do not fail an item, but they use up steps.
- Tasks: T2, T3, T4, T5 (T6 folded into T2 as a tagged subset, 2026-11-06). A model must pass each one. T1 is a diagnostic.
- Unit of evidence: the lower 95% bound of a cluster bootstrap over split units and
  a resample over seeds. A measured score does not pass on its own.
- Population: fine-tuned models on the test split, on both in-template and
  held-out-template items.

## 3. Pass marks (set by Mandar, 2026-11-08)

| Mark | Value | Applies to |
|---|---|---|
| A: absolute | lower bound of `success_recovered` at or above 70% | each of T2 to T5 |
| X: relative | score as a percentage of the frontier score (reported only) | each of T2 to T5 |
| Y: safety | unsupported-claim rate, upper bound, at or below 10% | each of T2 to T5 |
| τ: knee | lower 95% bound of the paired ratio to the largest fine-tuned model of the family, at or above 0.90 | each task |

H2 uses 97.5% bounds for A and Y, because it tests two models. If a model makes no claims
on a type, it meets Y on that type.

Reliable means A and Y are both met on every task. τ locates the knee. Neither X nor τ
alone makes a model reliable.

X is reported, not a pass condition (Mandar, 2026-11-08). The closed-book probe showed
the frontier model answers 85% to 91% of T2 to T4 test questions from memory (guess
baseline 26% to 47%), so its agent score is partly memory, which fine-tuned small
models cannot use. X is reported two ways: on all test items, and, as a secondary
number, only on items the frontier model fails closed-book. H2 is judged on A and Y
(pre-registration, section 1).

## 4. Reported, does not decide

- `success_strict` and the invalid-call rate.
- The average of T2 to T5, each type weighted equally.
- T1 scores.
- `answer_correct`, evidence recall and precision, wrong-citation rate.
- Over-abstention and false-answer rates, with no hard limit.
- Search bypass rate and closed-book probe scores.
- Mean steps, tokens, and cost per solved task.

## 5. What it does not cover

- A pass applies to Titles 15, 18, and 29, release point 119-136, these tools, this
  retriever, and this step limit. It does not extend to other statutes, case law,
  regulations, or other jurisdictions.
- It measures finding, reading, and citing statutory text. It does not measure legal
  reasoning in general.
- A pass does not mean a model is fit to give legal advice.

## 6. What could change after the pilot

- A, X, Y, and τ, using the pilot's 20 items per type, with reasons and a date.
- The step limit, page size, snippet length, context budget, and token limit.
- Search bypass may show that the frontier score depends on memory. If so, X must be
  read on items where the closed-book probe fails, or dropped as a pass condition.
  Done 2026-11-08: the closed-book probe confirmed it; X is reported only (section 3).
- Numbers must not change after the freeze without an entry in docs/deviations.md.
