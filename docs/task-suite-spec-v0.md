# Task-Suite Spec v0: Legal Agentic RAG Size Study

Status: DRAFT. Not frozen. Freeze date: ____ (target Nov 15, 2026).
Owner: Mandar. This spec is research design. It is not legal advice.

---

## 1. Purpose and scope

The task suite measures one thing: how reliably an agent finds, reads, and cites statutory text.
It does not measure legal reasoning in general.
The suite must work with any corpus that meets the requirements in Section 2.
Every item has a programmatic gold label and a programmatic check function. No LLM judge is used for the primary metric.

## 2. Corpus requirements (open decision: corpus choice)

The corpus must have:
1. Stable section IDs (for example "26 U.S.C. 6501").
2. Cross-references between sections ("as defined in section X").
3. Definition sections and exception clauses ("except as provided in").
4. At least 40 split units (a split unit is one chapter or one Act).
5. A license that allows redistribution of the text and the derived items.

License note (general information, not legal advice): US federal statutes are generally treated as public domain.
Confirm the terms of the exact source site before you publish the corpus or the items.
If the license is unclear, publish only the item IDs and the build scripts.

## 3. Agent environment (fixed for all models)

| Item | Setting |
|---|---|
| Retriever | BM25 + one embedding model, fused by reciprocal rank. Fixed top-k = 5. |
| Tools | `search(query)`, `read_section(section_id)`, `answer_with_citations(claims, citations)`, `abstain(reason)` |
| Step limit | 8 tool calls. Pilot may change it. Freeze it before the sweep. |
| Decoding | Small models: greedy (temperature 0). Frontier baselines: provider default sampling at one fixed reasoning setting, because these models do not accept temperature. |
| Logging | Every step: prompt hash, raw output, parsed call, tool result, token counts, latency. |

Answer format. `answer_with_citations` takes structured claims:
`{"claims": [{"slot": "...", "value": "..."}], "citations": ["sec_id", ...]}`.
Free text is allowed but is not scored.
This choice makes automatic checking possible. Record it as a design decision.

## 4. Task types

Each type maps to one capability. H3 compares the knee across these capabilities.

| ID | Capability | What the item asks | Gold label |
|---|---|---|---|
| T1 | Tool format and routing | Given a logged state, produce the next tool call. | Set of valid next actions |
| T2 | Single-hop lookup | A fact that sits in one section (a deadline, amount, duty, or penalty). | Value + 1 section ID |
| T3 | Multi-hop chaining | A fact that needs 2 or 3 sections: a comparison of two sections, or a penalty stated by reference. | Value + all required section IDs |
| T4 | Exception handling | A rule that has an exception or condition. The answer depends on the condition. | Value (yes / no, or a typed value) + the section that holds the rule and exception |
| T5 | Abstention | A question the corpus cannot answer. | Gold action = `abstain` |

Notes:
1. T1 is a diagnostic. It is derived from trajectories at fixed states (see Section 6).
2. T5 has two kinds of item. Kind A is out of corpus (the topic is absent). Kind B is a near miss (the topic is present, but the asked detail is absent, or the section is repealed or reserved).
3. Over-abstention is measured on T2 to T4 items. Those items are answerable.
4. Citation under distraction (formerly T6) is a tagged subset of T2, not a type (decided 2026-11-06, see `docs/decisions.md`). A distractor is a section in the top 5 search results for the question that has the same slot with a different value. Report T2 success separately for items with a distractor ranked above the gold section.

## 5. Item counts

Test set sizes. The minimum column is the fallback if hand-checking time runs short.

| Type | Test (target) | Test (minimum) | Dev | Train trajectories |
|---|---|---|---|---|
| T1 | 200 states | 120 | 50 | derived from all training trajectories |
| T2 | 150 | 100 | 50 | about 2,250 |
| T3 | 150 | 100 | 50 | about 3,100 |
| T4 | 100 | 80 | 40 | 300 |
| T5 | 100 (50 A + 50 B) | 80 | 40 | about 2,350 |
| Total | 700 | 480 | 230 | 8,000 to 10,000 |

Train size (decided 2026-11-07, Mandar). Target 8,000 to 10,000 trajectories, built as nested subsets of about 2,000, 4,000, and 8,000, with the same type shares in each. The M2 two-size slice trains on each subset; the final size is the smallest one after which the score stops rising. The corpus gives about 1,200 distinct train facts plus T4, so most trajectories repeat a fact in another wording or pairing. How: each fact gets several wordings, with train-only templates allowed; T3 compare in train may pair sections across a title and may pass the 3-use cap, with a cap on its share. Test and dev rules do not change. No train-only template appears in dev or test. As built: 8,003 train items (`gen_items.py train`; `docs/decisions.md`, M1 step 8).

Power check (simple rule). With n = 150 and a pass rate near 0.8, the 95% interval is about ±6.5 points.
Clustering by split unit makes it wider. Report cluster-bootstrap intervals, not simple ones.
If you need to separate two sizes that differ by 5 points, you need more items. Plan for this in the pilot.

Hand-check budget. Estimate 2 minutes per item.
- 100% of T3 and T5 test items: 250 items at target size, about 8 hours.
- As run (2026-11-08, Mandar): a model judge (claude-fable-5-1) pre-screens the T2, T3, and T5 hand-check items; Mandar checks every item it marks SUSPECT and a random 20% of the items it marks GOOD, per type. The error rate is from Mandar's checks. See `docs/decisions.md`, M1 step 15.
- T4: 10-item sample of the drafted items (2026-11-07, Mandar: at most 15 minutes), plus a check that each item's quote is in its section and nowhere else. This is weaker than a full hand-check.
- 25% random sample of T2 and T1 items.
- Then audit every item that all models fail. Those items often have wrong labels.

## 6. Item generation (programmatic)

Step 1. Parse the corpus into a section table: `section_id, unit_id, text, refs_out, is_definition`.

Step 2. Extract slots with patterns. Examples: "not later than N days", "fine of not more than $X", "term of not more than N years", "shall be subject to".
Each slot gives a value and a source section.

Step 3. Build items by type.
- T2: one slot from one section.
- T3: follow a `refs_out` edge or a defined term. The answer needs both sections.
- T3 (as built): compare (two sections of one chapter, the gold is the larger value), ref (penalty by reference), and finechain (train only: "fined under this title" through 18 USC 3559 and 3571). See `docs/decisions.md`, M1 step 6.
- T4: find a section with "except", "unless", or "provided that". Write one case where the exception applies and one where it does not.
- T4 (as built): generated items for prison terms that change with a condition (scripts/conditions.py), for train, dev, and test. The generator gives only 17 test and 1 dev item, so dev and test also hold items drafted by Claude from the statute text (template t4.hand). Train stays generated. claude-opus-5-5 must not be scored on T4 or the overlap must be disclosed; the primary baseline gpt-6.1-sol is not affected.
- T5A: take a question template and fill it with a topic that is absent from the corpus. Check by search that no section matches.
- T5B: ask for a slot that the section does not contain.
- T5B (as built): ask for the minimum prison term of a section that states only a maximum. The gold is `abstain` (detail absent).
- T5A (as built): T2 templates filled from sections of US Code titles outside the corpus.
- Distractor tags on T2 items: the retriever's top 5 for the question, minus the gold, filtered to sections with the same slot and a different value.

Step 4. Write questions from templates. Hold out 30% of the templates for the test set only.
Report results on in-template and held-out-template items. A large gap means the model learned templates.

Step 5. Build gold trajectories with a scripted policy (search, read, answer or abstain).
Training data uses only these trajectories. No proprietary API output is used.

Step 6. Derive T1 states. Take gold trajectory prefixes. For each prefix, record the set of valid next actions.
Example: after a search that returns the target in the top 5, the valid actions are `read_section(target)` and `read_section(other result)`; a second `search` with a changed query is also valid.
Decide the valid set in writing before you freeze.

## 7. Splits and leakage rules

1. Split by split unit (chapter or Act). Use 70% train, 10% dev, 20% test. Never split by item.
2. A chain that crosses units goes to one split by its anchor section. If its parts fall in two splits, drop the item.
3. Text from test units must not appear in any training prompt, tool result, or retrieved context.
4. Run n-gram overlap (13-gram) between train and test. Report the maximum overlap.
5. Closed-book probe. Ask the frontier model each test question with no tools. A high score means the item is guessable or contaminated. Report it per type.
6. Freeze the test manifest with a hash before any training run.

## 8. Check functions

All checks are deterministic.

```python
def normalize(x: str) -> str:
    # lowercase; collapse whitespace; strip punctuation except . $ %
    # numbers: remove commas, map number words to digits (30 = thirty)
    # money: "$5,000" -> "5000 usd"; dates -> ISO 8601

def check_format(call, corpus) -> bool:
    # JSON parses; tool in allowed set; args match schema;
    # any section_id exists in the corpus index (no invented IDs)

def check_route(state, call) -> bool:
    # call in gold_action_set(state) and check_format(call)

def check_answer(pred_claims, gold) -> bool:
    # per slot: normalize(pred.value) == normalize(gold.value)
    # yes/no/conditional: exact match on the label, then on the value

def evidence_recall(cited, gold_required) -> float:
    # |cited ∩ gold_required| / |gold_required|

def evidence_precision(cited, gold_required, gold_optional) -> float:
    # |cited ∩ (required ∪ optional)| / |cited|

def unsupported_claims(pred_claims, cited, corpus) -> int:
    # claim is supported if normalize(value) occurs in the text
    # of at least one cited section. Count claims that fail.

def read_before_cite(traj, cited) -> bool:
    # every cited section had at least one successful read_section in this run

def search_bypass(traj, gold_required) -> float:
    # share of gold sections read without appearing in any search result
    # reported only; not part of success

def check_abstain(traj, gold) -> bool:
    # gold.action == "abstain" and the final call is abstain

def success_recovered(traj, gold) -> bool:
    # PRIMARY. success_strict without "zero invalid calls": invalid calls the
    # model corrected are allowed, and they still use up steps. All other parts
    # are the same: ends within step limit, final answer or abstention correct.

def success_strict(traj, gold) -> bool:
    # ends within step limit AND zero invalid calls
    # AND (answerable: answer correct AND evidence_recall == 1
    #                  AND unsupported_claims == 0 AND read_before_cite
    #      unanswerable: final call is abstain)
```

Metrics to report per type, per size, per seed:
1. `success_recovered` (primary), reported with `success_strict` beside it.
2. `answer_correct` (lenient).
3. Evidence recall and precision.
4. Unsupported-claim rate = unsupported claims / total claims.
5. Invalid-call rate (all steps).
6. Over-abstention rate (answerable items where the model abstains).
7. False-answer rate (unanswerable items where the model answers).
8. Mean steps, tokens, and cost per solved task.
9. Search bypass rate (gold sections read without appearing in a search result).

Scope of "reliable": judged on T2 to T5. A model must pass each of them. T1 is a diagnostic and does not count.
Also record the average of T2 to T5, with each type weighted equally. The average is reported only; it cannot make a model pass.

Warning on the support check. A value can appear in a cited section by chance.
Therefore also report wrong-citation rate (cited section not in gold) beside the unsupported-claim rate.

## 9. Validation gates for the suite (run before the sweep)

1. Oracle test. The scripted gold policy must score 100% on both `success_recovered` and `success_strict` on all test items. Any failure is a bug in a checker or a label.
2. Mutation test. Change each gold answer, citation, or action in 20 ways. Each checker must reject every change.
3. Floor. Run (a) a BM25 top-1 baseline with no model, and (b) a small model with no retrieval. Both must score low. If not, the items are too easy.
4. Ceiling. Run the frontier model with the gold sections given. It must score near 100%. If not, the format or checker is the limit.
5. Hand-check. Complete the Section 5 budget. Record the error rate you find.
6. Leakage. Complete Section 7, items 4 and 5.

## 10. Baselines

1. Primary frontier baseline: gpt-6.1-sol, reasoning effort medium, Responses API. H2 and H4 are judged against it; it also runs T08, the ceiling gate, the closed-book probe, and the pilot. Optional secondary: claude-opus-5-5, full test only, a robustness check that does not judge H2. Neither provider offers a dated snapshot, so record the model ID, the run dates, and the model name returned with each response. Same tools, same prompt, native function calling. Record price per million tokens on the run date.
2. Each small model, base (no fine-tuning), same prompt.
3. Each small model, LoRA fine-tuned. Same data, same recipe, same hyperparameter budget for every size.
4. Optional ablation on a 2-size slice: constrained JSON decoding on or off.

The base-model baseline separates the effect of fine-tuning from the effect of size.

## 11. Analysis plan (summary)

Warning. You will have about 6 to 7 sizes in two families. This is too few points to fit a flexible curve.
Therefore define the knee in two ways, and say which one is primary.

1. Primary, operational knee: the smallest size whose lower 95% bound on `success_recovered` is at least τ times the score of the largest fine-tuned model. Set τ before the sweep (placeholder 0.95).
2. Secondary, model-based knee: fit a saturating curve and a log-linear curve in log(size). Compare by leave-one-size-out error. Report the knee only if the saturating curve wins.

Fit each family separately. Do not pool the two families in one curve. The families differ in architecture and pretraining, so size is confounded with family.
Use a cluster bootstrap over split units and a resample over seeds for all intervals.
Run the analysis per task type for H3.

---

# Pre-registration template

Copy this section. Fill every field. Commit it with a git tag. Record the date and the SHA-256 of the spec, the test manifest, and the checker code.

```
PRE-REGISTRATION
Study title:
Author:
Registration date (UTC):
Git tag / commit:
SHA-256 (spec):
SHA-256 (test manifest):
SHA-256 (checker code):

1. QUESTION AND HYPOTHESES
Research question:
H1 (knee exists):
   Null:
   Falsified if:
H2 (small model sufficient):
   X = ___ % of frontier success_recovered (lower 95% bound)
   Y = ___ unsupported-claim rate (upper 95% bound)
   Null:
H3 (knee differs by capability):
   Test:
   Null:
H4 (cost, exploratory):
   Cost assumptions (GPU price, utilization, tokens):

2. DEFINITION OF "RELIABLE" (frozen)
Metric:
Threshold:
Interval rule:
Per type or overall:
Date written:

3. DATA
Corpus name and version:
License and source URL:
Number of split units (train / dev / test):
Item counts per type (test):
Template hold-out fraction:
Hand-check protocol and result:

4. AGENT ENVIRONMENT
Retriever settings:
Tool schemas (attach):
Step limit:
Decoding settings:
Prompt version (hash):

5. MODELS
Families and sizes (verified availability, date):
Frontier model IDs, reasoning setting, and run dates (primary and optional secondary):
Fine-tuning method (LoRA settings):
Hyperparameter budget per size:
Seeds (number and values):

6. METRICS (primary and secondary, with check-function version)

7. ANALYSIS
Knee definition (primary):  tau = ___
Secondary curve fits:
Interval method:
Multiple-comparison handling:
Per-type analysis:

8. EXCLUSIONS AND STOPPING RULES
Run exclusion criteria (for example crashes, timeouts):
What happens if the oracle test fails:
What happens if the floor check fails:

9. KNOWN LIMITS
(Write them now: one jurisdiction, statutory text only, programmatic labels,
 two model families, three seeds.)

10. DEVIATION LOG (append only after freeze)
Date | Change | Reason | Effect on claims
```

---

## Open items for the next session

1. Choose the corpus and confirm its license.
2. Decide the structured answer schema (Section 3).
3. Write 8 to 10 slot patterns and test them on 50 sections.
4. Run a pilot of 20 items per type with the frontier model. Use it to set the step limit and check the cost.
5. Set X, Y, and τ. Write them with a date.
