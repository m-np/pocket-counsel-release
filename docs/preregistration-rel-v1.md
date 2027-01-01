# Pre-registration addendum rel-v1: graded reliability and gap closed (FROZEN)

Status: frozen 2026-12-31, approved by Mandar the same day. Git tag `prereg-rel-v1` points to the commit that holds this file.
`prereg-v0` and docs/reliable-definition-draft.md are not changed.

## Why, and what was known when this was written

- Written after every result in the paper was known: the main sweep, the frontier agent, the
  untrained baselines (C2), Title 42, and the ablations. This addendum is post hoc.
- The registered definition makes "reliable" a yes/no answer per question type (marks A and
  Y on each of T2 to T5). Under it, H2 is not supported: no model is reliable, because no
  model meets mark A on T4. The yes/no answer cannot separate a model that nearly passes from
  one that is far from the bar (Mandar, 2026-12-31).
- This addendum adds a graded answer to "how reliable is a model?". It does not change the
  registered rule, the marks, or the H2 verdict, which are reported as registered.
- No new run is needed. The score uses existing runs only, and its definition does not
  depend on which models score well: the task weights are the registered equal weights.

## Definition

- Reliability score S: mean `success_recovered` over T2, T3, T4, and T5, each type weighted
  equally. This is the registered score (docs/reliable-definition-draft.md, section 4), now
  read as the graded answer: the share of held-out items a model solves, on an absolute 0 to 1
  scale. T1 is a diagnostic and has no frontier or untrained run, so it is not in S.
- Gap closed G = (S_trained - S_untrained) / (S_frontier - S_untrained).
  - S_trained: the fine-tuned model, mean of seeds 0, 1, 2 (main sweep).
  - S_untrained: the same model before fine-tuning (review item C2), in the setting (agent
    or retrieve-then-read) with the higher S. A higher S_untrained leaves less gap to close,
    so this is the stricter choice.
  - S_frontier: the frontier agent run (gpt-6.1-sol, same tools, retriever, and step limit).
- G is the share of the gap between the untrained model and the frontier agent that
  fine-tuning closes. 0: no better than before fine-tuning. 1: as good as the frontier agent.
  G is not clipped.
- Uncertainty: 95% interval from one cluster bootstrap over split units (2,000 draws), shared
  by the trained, untrained, and frontier runs; trained seeds are resampled as in the M4
  analysis.

## Caveats reported with S and G

- S and G average over types, so one weak type can hide behind three strong ones. Beside them we
  report, per type, the trained rate as a share of the frontier's, and name the weakest type.
- G is relative to two reference runs; S is absolute but has no pass line. The registered marks A
  (absolute success) and Y (unsupported claims) stay the yes/no test.
- The frontier agent answers many T2 to T4 questions from memory (closed-book probe), so
  G = 1 is an upper reference, not a ceiling only retrieval can reach.

## How the paper uses it

- Results lead with S and G as the answer to "how reliable is each model?". The registered H2
  verdict (yes/no, marks A and Y) is stated beside it, with the T4 caveat.
- Code: scripts/reliability_score.py; output: results/reliability/summary.json and report.md;
  tests: tests/test_reliability_score.py.
