# Paper Skeleton v0 (structure only, no prose)

Working title: How Small Can a Legal Agent Be? Locating the Capability Knee of Small Language Models in Agentic Retrieval over Statutory Text
Status: SKELETON. You write all text. Each line below is a prompt for what the section must answer.
Venue-neutral. Fits IEEE TCSS or IJCNN. Check page limits at the Nov 24 gate.

---

## Abstract (write last; 5 slots)
1. Problem: why on-premises, small legal agents matter.
2. Gap: no study locates the size threshold per capability.
3. Method: one sentence on the environment, models, and suite.
4. Result: the knee per capability, with intervals. (Fill from data.)
5. Implication: the practical size recommendation and its limits.

## 1. Introduction
- Q1. Why would anyone run a small legal agent on-premises? (privacy, cost, control)
- Q2. What do we not know? (the size at which each agent skill becomes reliable)
- Q3. What do we do? (controlled size sweep, fixed environment)
- Contributions (3 or 4 bullets, each testable):
  1. A task suite with programmatic checks for six agent capabilities.
  2. A controlled size sweep (same data, recipe, tools) across two families.
  3. Per-capability knee estimates with intervals.
  4. A cost-per-solved-task analysis (conditional).
- Scope sentence: one corpus, statutory text, no claim about other legal systems.

## 2. Related work (4 buckets)
1. Small models as agents (position and evidence).
2. Fine-tuning small models on agent trajectories.
3. Legal RAG benchmarks and legal hallucination studies.
4. Scaling and emergence: how metric choice changes apparent thresholds.
- Closing paragraph: what is new here, in one sentence.

## 3. Study design
3.1 Environment: retriever, four tools, step limit, logging. (Spec Section 3)
3.2 Corpus: source, license, size, split units.
3.3 Task suite: six types, counts, check functions. (Spec Sections 4 to 8)
3.4 Splits and leakage controls.
3.5 Models: families, sizes, availability, context lengths, license.
3.6 Training: gold trajectories, LoRA settings, seeds, hyperparameter budget.
3.7 Baselines: frontier snapshot, base small models.
3.8 Definitions frozen before the sweep: "reliable", knee, X, Y, tau. Cite the pre-registration (date, hash).

## 4. Results
4.1 Suite validation: oracle, floor, ceiling, hand-check error rate, leakage probe.
4.2 Main curve: success_recovered vs size, per family, with intervals. success_strict beside it.
4.3 Knee estimate (primary operational, secondary curve fit).
4.4 Per-capability curves (H3): one panel per task type.
4.5 Frontier comparison (H2): ratio with lower bound, unsupported-claim rate.
4.6 Cost (H4, conditional): cost per solved task and break-even volume.
- Rule: report every pre-registered hypothesis, including those that fail.

## 5. Ablations (see priority list below)

## 6. Error analysis
- Failure taxonomy per size: bad format, wrong tool, wrong section, missing hop, wrong value, unsupported claim, over-abstain, false answer, step-limit loop.
- Which failure type disappears first as size grows?
- Five worked trajectory examples (two fail, two pass, one surprising).

## 7. Discussion
- What the knee means for practitioners (a rule of thumb with its conditions).
- Hybrid design: which steps can a small model own?
- What would change the knee? (data size, retriever, corpus)

## 8. Limitations (write plainly)
One jurisdiction. Statutory text only. Programmatic labels. Two families. Three seeds. LoRA only (plus ablation). Greedy decoding. Pinned frontier snapshot.

## 9. Ethics and responsible use
- Not legal advice; research system only.
- Hallucinated citations are a harm in legal settings; state the measured rate.
- Data license and release plan.

## 10. Reproducibility
- Public repo: item builder, checkers, training scripts, trajectory logs.
- Hashes of the frozen spec, manifest, and checkers.
- Compute used (GPU-hours measured, not estimated), price on the run date.
- Deviation log from the pre-registration.

## Appendix
A. Full pre-registration. B. Tool schemas and prompts. C. Slot patterns and templates. D. Per-seed tables. E. Hyperparameters. F. Cost model assumptions.

---

# Ablations: priority order

Run the must-haves. Add the others only if time and budget allow.

| # | Ablation | Question it answers | Scope | Priority |
|---|---|---|---|---|
| A1 | Training data size (500 / 1k / 2.5k / 5k trajectories) | Does the knee move with data? Is "size" really "data per size"? | 2 sizes (smallest, near knee) | MUST |
| A2 | Initialization: base vs post-trained checkpoint | Does prior instruction tuning change the knee? | All sizes if cheap, else 2 | MUST |
| A3 | Retriever: BM25 only / hybrid / oracle evidence | Are failures from retrieval or from the agent? | 3 sizes + frontier | MUST |
| A4 | LoRA vs full fine-tuning (rank sweep for LoRA) | Does LoRA cap the small models? | 2 sizes | MUST (small) |
| A5 | Constrained JSON decoding on / off | How much of T1 is just format? | 2 sizes | SHOULD |
| A6 | Step limit (4 / 8 / 12) | Do small models need more steps? | 2 sizes | SHOULD |
| A7 | Template held-out vs in-template | Did the model learn templates? | Free (from the main run) | MUST (free) |
| A8 | Open mid-size anchor (about 7B to 8B, same recipe) | Is the plateau real? Is the knee above 3B? | 1 model | SHOULD |
| A9 | Falcon-H1 1.5B vs 1.5B-Deep (width vs depth) | Does depth matter at equal size? | 1 pair | OPTIONAL |

Warning on A1. It matters most. A reviewer will ask whether a larger model "wins" because it learns faster per example. A1 answers this.

---

# Reading list

Status key: VERIFIED = I checked the source in this session. RECALLED = from memory. Verify the details before you cite.

## Tier 1: read first (they define your design)

| Paper | Status | Use in your project |
|---|---|---|
| Belcak et al. 2025, "Small Language Models are the Future of Agentic AI" (arXiv 2506.02153) | VERIFIED | A position paper. It argues small models suffice for most agent work. It gives no controlled size sweep. Your study supplies the evidence. Cite it as the motivation and the claim you test. |
| Chen et al. 2023, "FireAct: Toward Language Agent Fine-tuning" (arXiv 2310.05915) | VERIFIED | Closest method. It fine-tunes small models on agent trajectories and studies data scale. Borrow the data-scale design (A1). It used GPT-4 trajectories. You use programmatic ones. State this difference. |
| Zhao et al. 2025, "MobileLLM-R1" (arXiv 2509.24945, ICLR 2026) | VERIFIED | Source for your 140M / 360M / 950M models. Read the context lengths and the license. |
| TII 2025, "Falcon-H1" technical report (arXiv 2507.22448) | VERIFIED | Source for 0.5B / 1.5B / 3B. It is a hybrid attention + SSM model, so check LoRA and serving support. |
| Pipitone and Houir Alami 2024, "LegalBench-RAG" (arXiv 2408.10343) | VERIFIED | Legal retrieval benchmark. Its limit: single-source queries, no multi-hop. Your T3 and T4 fill that gap. |

## Tier 2: methods you need

| Paper | Status | Use |
|---|---|---|
| Schaeffer et al. 2023, "Are Emergent Abilities of Large Language Models a Mirage?" | RECALLED | Warns that discontinuous metrics create fake thresholds. Your knee claim must survive this. Report a continuous metric (evidence recall, answer score) beside `success_strict`. |
| Wei et al. 2022, "Emergent Abilities of Large Language Models" | RECALLED | The claim that Schaeffer et al. challenge. |
| Kaplan et al. 2020; Hoffmann et al. 2022 (Chinchilla) | RECALLED | Functional forms for size scaling. |
| Miller 2024, "Adding Error Bars to Evals" | RECALLED | Cluster-aware intervals for eval scores. Matches your bootstrap by split unit. |
| Hu et al. 2021, "LoRA" | RECALLED | Method citation. |
| Biderman et al. 2024, "LoRA Learns Less and Forgets Less" | RECALLED | Supports ablation A4. |
| Yao et al. 2022, "ReAct" | RECALLED | Agent loop format. |
| Gao et al. 2023, "ALCE" (citation evaluation) | RECALLED | Prior work on measuring citation support. Compare with your string-based check. |
| Magesh et al. 2024, legal research tool hallucination study (Stanford) | RECALLED | Motivates the unsupported-claim metric. |

## Tier 3: legal NLP context

| Paper | Status | Use |
|---|---|---|
| Guha et al. 2023, "LegalBench" | RECALLED (named in the LegalBench-RAG text I checked) | Task taxonomy for legal reasoning. |
| Holzenberger et al. 2020, SARA (statutory reasoning) | RECALLED | Statutory reasoning data. |
| Zheng et al. 2025, "A Reasoning-Focused Legal Retrieval Benchmark" | Title seen in search results; details not checked | Statute retrieval. |
| LexRAG; LRAGE (legal RAG evaluation tool) | Titles seen in search results; details not checked | Compare tooling. |

## What to reproduce (the "reproduce one published number" gate)

Option 1 (recommended): one benchmark number from a small model's model card.
- Pick the smallest model you will train. Run its published eval with `lm-eval-harness`. Match within the stated noise.
- This proves your loading, tokenizer, chat template, and serving stack work. Do it for one model per family.

Option 2 (optional): retrieval recall at k on LegalBench-RAG-mini with your retriever.
- This tests your retriever code and metric code.
- Limit: that corpus is contracts, not statutes. It checks your code, not your corpus.

Do not try to reproduce FireAct end to end. It needs GPT-4 trajectories and a search API.

---

# Risks found while checking sources (read before you freeze)

1. Context length. MobileLLM-R1 base models have 4K context. The post-trained ones have 32K. Falcon-H1-0.5B base has 4K (16K after SFT). A trajectory with several statute sections can exceed 4K tokens. Fix: cap section length in `read_section`, or train from the post-trained checkpoints. This links to ablation A2.
2. License. The MobileLLM-R1 and Falcon-H1 pages gave different license statements across sources (Apache 2.0 vs a Falcon-LLM License on one model page). Read the license text on each model page before you publish weights or trajectories.
3. Chat template. Meta says MobileLLM-R1 is not a general chat model. You must define your own tool-call format and train it in. Do the same for every size to keep the recipe equal.
4. Architecture confound. Falcon-H1 is a hybrid attention + SSM model. MobileLLM-R1 is a standard transformer. Size and family differ together. Fit each family separately. Do not claim a single knee across families.
5. Overlap in sizes. Your bridge near 0.5B to 1B is MobileLLM-R1-360M / 950M and Falcon-H1-0.5B. The two families differ in pretraining tokens (Falcon-H1 0.5B: 2.5T per the report; MobileLLM-R1-950M: 4.2T). Record training tokens per model in a table.
