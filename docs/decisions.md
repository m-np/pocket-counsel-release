# Decisions log

## T01 corpus source (draft, 2026-11-02)
- Source: OLRC US Code, XML (USLM 1.0, schema 1.0.15)
- Release point: 119-136 (add any "except" text from the download page)
- Downloaded: 2026-11-02
- Files: 58 XML files (53 titles + 5 appendices, inferred)
- Tree hash (sha256 of the sorted per-file sha256 list):
  e528f62b64145a8de8c8ff00d9ff118b2d0e2bb2cebe644a2a507873b84eabf8
- Title 15 is non-positive law (is-positive-law: no). Note in limitations.
- Title set (decided 2026-11-02): Titles 15, 18, 29
  - Profile (count_uslm_v2.py): 330 chapters, 4,541 active sections,
    405 inactive, ~33.6% of active sections have a number slot.
    Passes the rule (>= 40 chapters, 1,500-5,000 active, some repealed).
  - Positive law: 18 yes; 15 and 29 no. Note both in limitations.
  - Body-only cross-refs (excluding notes): 39% of active sections cite
    another section in the set; 62% of ref links resolve inside it.
    Title 18 is weak here (16%). count_uslm_v2 pct_xref includes notes.
  - Why not all titles: T5 kind A needs out-of-corpus topics; a large
    index makes retriever misses dominate the size curve; per-title
    parser quirks; time. Index-all-titles is a possible ablation only.
- Split unit (decided 2026-11-02): chapter, stratified by title. Each of
  Titles 15, 18, 29 is split 70/10/20 (train/dev/test), separately, as in spec
  section 7. (An earlier note said ~30% in test; that mixed it up with the 30% of
  question templates held out. Corrected 2026-11-06.)
  Reason: Title 29 has 24 chapters with active sections and the top 3 hold
  54% of them; an unstratified draw could tilt the test set.
- T04 note: some section IDs use an en dash (e.g. /us/usc/t7/s950cc–2).
- T03 note: section length p95 is 7.8k-19k chars; max 240k (Title 15).
  read_section needs a fixed page/cap rule.
- License note (checked 2026-11-02, closed 2026-11-03; not legal advice):
  - Publisher: OLRC, US House of Representatives (meta/publisher = OLRC,
    docPublicationName = Online@119-136, USCConverter 1.7.2).
  - Basis: 17 U.S.C. 105(a), read from usc17.xml at this release point:
    "Copyright protection under this title is not available for any work
    of the United States Government".
  - The XML files carry no license or rights metadata.
  - OLRC site terms: Mandar's own search (2026-11-02) found no restriction.
    uscode.house.gov blocked automated fetches.
  - Email to OLRC sent 2026-11-02, awaiting reply. Asked: (1) any limit on
    research use of the bulk XML; (2) may a dataset with section text,
    cited by title/section/release point, be published; (3) preferred
    attribution or disclaimer wording; (4) whether non-positive law titles
    differ. Planned disclaimer: "copy from OLRC at release point 119-136;
    not the official version of the law."
  - OLRC reply received 2026-11-03 (Office of the Law Revision Counsel, by
    email; Mandar keeps the original). Summary:
    - The Code on uscode.house.gov is a US Government work, not subject to
      copyright under Title 17.
    - (1) No OLRC restriction on use of the bulk XML files.
    - (2) No OLRC restriction on publishing a dataset with section text,
      cited by title, section, and release point.
    - (3) No required wording. Suggested: say the data was downloaded from
      https://uscode.house.gov/ and that OLRC does not endorse and did not
      participate in the study. Making the nature of the data clear is up to us.
    - (4) Positive-law status makes no difference.
  - DECIDED (T01 closed, 2026-11-03): corpus text and derived items may be
    published. Each upload to HF still needs Mandar's go-ahead.
  - Required notice for any published data (draft wording, Mandar to edit):
    "Section text was downloaded from the United States Code website
    (https://uscode.house.gov/), OLRC release point 119-136. It is not the
    official version of the law. The Office of the Law Revision Counsel does
    not endorse this study and did not participate in it."
  - The no-reply fallback (IDs and build scripts only) is no longer needed.

## T02 models (draft, 2026-11-02)
- All 6 planned sizes exist on HF, with base and post-trained repos. Table: docs/models.md
- MobileLLM-R1 is gated and FAIR NC licensed. Falcon-H1 is open, Falcon-LLM License.
- Open: which MobileLLM-R1 variant (base 4k vs post-trained 32k); common context
  budget (<= 16k, set by Falcon-H1 0.5B); renew HF token.

## T03 schema design (decided 2026-11-02; v0.1 draft until M1 freeze)
- D1 Section ID shown to the model: "<title> USC <section>", e.g. "15 USC 1681c-1".
  - ASCII hyphen. USLM en dashes map to hyphens; surrounding spaces are stripped.
  - Pattern: ^[0-9]+ USC [0-9]+[A-Za-z]*(-[0-9]+[A-Za-z]*)*$
  - Checked 2026-11-02 on Titles 15, 18, 29: every active section fits. 165
    inactive entries do not: 125 ranges like "81...134" and 40 entries that
    cover two sections in one element (identifier "/us/usc/t15/s32 /us/usc/t15/s33").
    Neither kind is addressable; T5B uses the 240 single inactive sections.
  - The USLM path (/us/usc/t15/s1681c–1) is stored separately in the section table.
- D2 read_section is paged: read_section(section_id, page=1). Result gives page and n_pages.
- D3 Page size is counted in characters, not tokens (the 3 tokenizers differ).
  Value set after the T08 pilot, then frozen. Same for every model.
- D4 search(query) returns at most 5 results: section_id, heading, snippet.
  No k argument. Snippet length is fixed in characters (value set with D3).
- D5 Claim slots: closed list of 8, defined in schemas/v0.1/answer.json.
  deadline, max_fine_usd, max_prison_years, min_prison_years, amount_usd,
  applies, condition, defined_term. Max 4 claims, 1-5 unique citations.
  Optional free-text "text" field, logged and never scored (spec section 3).
- D10 Values are typed. Numbers are JSON numbers, not strings ("5" and "five"
  are invalid). deadline = {number, unit in days/months/years}.
  max_prison_years also accepts "life". applies = yes/no/conditional.
- D11 Scoring of free-text slots (confirmed by Mandar 2026-11-06):
  - defined_term: normalized exact match. The term is short and verbatim.
  - condition: not exact match. Deterministic span check instead: the value
    must occur in a cited section, and token overlap (F1) with the gold span
    is reported as a continuous score. For success_strict, T4 is scored on
    applies + typed value + rule and exception citations; condition is not
    part of success_strict.
- D6 Citations: one list per answer (spec section 3). Per-claim citations: maybe v0.2.
- D7 abstain(reason): reason in {not_in_corpus, detail_absent, section_inactive}.
  Logged, not scored.
- D8 Invalid call: the environment returns an error result, counts it, and the
  run continues until the step limit. success_strict still fails.
- D9 Canonical call: {"name": ..., "arguments": {...}}. A per-family adapter (T06)
  maps it to and from each chat template.

## T04 section table (draft, 2026-11-02)
- Builder: scripts/build_sections.py (JSONL, one row per section). Output is
  outside the repo: $PC_DATA/sections/sections_v0.jsonl
  sha256 269bcfc12b0561faccf82a8b149630ccc4fc9662d01857869ee9a10ad7fed2f8
  (rebuilt 2026-11-02: footnote markers dropped; refs_text added)
- Rows: 4,946 (Titles 15, 18, 29). Active: 4,541. Not addressable: 165. Every
  section sits in a chapter (unit_id = innermost chapter).
- Text: one line per structural element; notes, source credits, and TOC left out.
  Tables render as "cell | cell". Bare level numbers join the next level,
  e.g. "(3) (A) ...", as on uscode.house.gov.
- Finding: 69 active Title 18 sections are "(Rule)" stubs (e.g. 18 USC 3002).
  Their only content is a note pointing to the Federal Rules of Criminal
  Procedure, so text is empty. Decided 2026-11-02: exclude from the search index
  and from item generation (rows stay in the table). Active sections with text:
  4,472 (still in 1,500-5,000).
- Finding: many cross-references are untagged plain text ("section 2331").
  refs_out keeps tagged <ref> only (exact). Sections with any same-title ref,
  tagged vs tagged + text pattern: Title 15 54% -> 57%, Title 18 31% -> 47%,
  Title 29 64% -> 67%. Revisit only if T3 is short of items.
- Hand-check: 20 rows from scripts/sample_sections.py (seed 20261102), sheet at
  $PC_DATA/sections/handcheck_20.md.
- Hand-check result (Mandar, 2026-11-02): 18 of 20 PASS on all six checks.
  - Row 6, 15 USC 3373: FAIL on refs_out. Missing 3363, 3315, 3317. Cause: those
    are untagged plain text in the XML; refs_out keeps tagged refs only. Not a
    parse error, but a definition gap (the official site links them).
  - Row 18, 29 USC 1306: PASS (confirmed by Mandar).
  - Found while reviewing row 6: footnote markers leaked into text
    ("3315(b)(3)(B) 1 of this title"); ~1,100 markers in the 3 titles. Fixed:
    <ref class="footnoteRef"> is now skipped. Fixture test added.
- Plain-text refs (decided 2026-11-02, after row 6): new field refs_text holds
  section IDs cited only as plain text; refs_out stays tagged-only (exact).
  Rules (scripts/build_sections.py, text_refs):
  - "section N ... of this title" -> this title; "of title T" -> title T.
  - "section N of the/such/this Act ..." -> skipped (Act section number).
  - Bare "section N" -> this title only in positive-law titles (18).
  - "T U.S.C. N" -> title T; "T U.S.C. N note" -> skipped.
  - Lists ("78f, 78o-3, or 78q-1") give every number; subsection lists
    ("3363(b), (c), or (g)") give the section only.
  - "9304-9308" (plain numbers, right side at least as long) is a range:
    endpoints only. No real section ID in the corpus has that shape.
  - Refs to a parsed title must exist in the table (drops sections inside
    range entries, e.g. 3315 and 3317 in "3311...3333", repealed).
  Effect, active sections with an in-corpus ref, tagged -> tagged + text:
  Title 15 46% -> 50%, Title 18 18% -> 39%, Title 29 56% -> 60%.
  Row 6 now resolves 3363; 3315 and 3317 are not addressable (D1).
- refs_text precision check: 20 refs, sheet at
  $PC_DATA/sections/handcheck_refs_20.md (seed 20261102).
  Result (Mandar, 2026-11-03): 20 of 20 real citations. Precision lower 95%
  bound (Clopper-Pearson, 20/20) is 83%. Recall of the rules was not measured
  (refs the patterns miss are not counted).
- T04 CLOSED 2026-11-03: section table 20/20 hand-checked; refs_text 20/20.

## T05 retriever (decided 2026-11-03; frozen at M1 unless recall forces a change)
- Embedding model: BAAI/bge-base-en-v1.5 (MIT, 110M, 512 tokens), revision
  a5beb1e3e68b9ab74eb54cfd186867f64f240e1a. Query prefix: "Represent this
  sentence for searching relevant passages: ". Normalized vectors, dot product.
  Shortlist considered: gte-modernbert-base, Qwen3-Embedding-0.6B. Excluded:
  models needing trust_remote_code (nomic, arctic-m-v2), gated Gemma license.
- No vector database. ~13.8k chunks x 768 floats (~40 MB) fit in memory; exact
  search with NumPy. Exact and deterministic; one fewer dependency.
- Documents: 4,472 active sections with text (the 69 "(Rule)" stubs left out).
- BM25: rank_bm25 BM25Okapi, k1 = 1.5, b = 0.75, on heading + text per section.
  Tokens: lowercase words; section numbers like 1681c-1 stay whole.
- Chunks (embeddings only): <= 1,500 chars, packed at line ends; long lines split
  at sentence ends. Heading prepended to each chunk. A section scores by its
  best chunk.
- Fusion: RRF, k = 60, depth 100 per list. Top 5 (D4). Ties broken by section ID.
- Snippet: from the best chunk, starting at the line with the most query words;
  300 chars (provisional; frozen with D3 after the T08 pilot).
- Index lives outside the repo: $PC_DATA/index/bge-base-v0
  (manifest.json holds model revision and SHA-256 of sections, chunks, vectors).
  The retriever refuses to load if the section table changed.
- Eval questions: eval/t05_questions_20.jsonl (sha256 6c152e70...c8dd8c417).
  Drafted with an AI assistant without running the retriever; gold sections
  checked in the section table; reworded and verified by Mandar against OLRC.
  15 plain-language, 5 legal-style; 7/7/6 across Titles 15/18/29. Used only to
  check the retriever, never for training or as task items.
- Result (2026-11-03), recall@5. Reproduce with:
  python3 -I scripts/retriever.py eval SECTIONS.jsonl INDEX_DIR eval/t05_questions_20.jsonl
  | group      | BM25 | dense | fused |
  | all (20)   | 0.65 | 0.75  | 0.70  |
  | plain (15) | 0.60 | 0.73  | 0.67  |
  | legal (5)  | 0.80 | 0.80  | 0.80  |
  | Title 15   | 0.29 | 0.57  | 0.43  |
  | Title 18   | 0.71 | 0.71  | 0.71  |
  | Title 29   | 1.00 | 1.00  | 1.00  |
  An earlier run with r13 worded "robbery" (not "bank robbery") gave fused
  0.65; the question was ambiguous (1661, 2111, 2114 are also robbery) and
  was reworded before this result.
- Findings: BM25 fails on plain wording with no word overlap ("lie to an FBI
  agent" vs "false ... statement": rank 1,951). Equal-weight RRF lets the weak
  list pull down dense hits (r01: dense 4 -> fused 9). n = 20, so the
  dense-vs-fused gap is 1 question here; 95% interval on 0.70 is about +-0.2.
- T05 DONE 2026-11-03 (recall@5 recorded). The retriever configuration is NOT
  tuned on these 20 questions.
- Open (proposed): choose between RRF, dense-weighted RRF, and dense only on
  the M1 dev items (hundreds of questions), then freeze on Nov 15 and log it
  as a design decision. Mitigation: the agent may search several times
  within the step limit, so single-shot recall@5 is a pessimistic bound.

## Data location (2026-11-03)
- All data (corpus XML, section table, index, hand-check sheets) lives outside
  the repo, in the folder named by the environment variable PC_DATA. Each
  machine sets it (README, "Data location"). Docs write paths as $PC_DATA/...
  and never as machine paths.
- Hashes checked after moving the folder: sections_v0.jsonl 269bcfc1...,
  emb.npy 0f16c588...; 58 XML files.

## T06 agent loop (2026-11-03; provisional values frozen after the T08 pilot)
- scripts/agent.py: Corpus, Env, StepLogger, run_item. scripts/adapters.py:
  system prompt, tool definitions, parse_output, ScriptedPolicy, HFPolicy.
- Env: every call goes through validate_call with all addressable section IDs
  (inactive sections are readable, for T5B). Invalid call -> error result, the
  step counts as invalid, the run continues (D8). Step limit 8.
- read_section pages: section text packed at line ends into pages of at most
  PAGE_CHARS = 4,000 characters (provisional, D3).
- Item status: answered / abstained / step_limit / context_exceeded, written to
  <run_id>.items.jsonl. Step records go to <run_id>.steps.jsonl and are checked
  against schemas/v0.1/step_log.json before writing. A run_id is never reused.
- One system prompt and one set of tool definitions for every model. Each
  family's own chat template renders them (apply_chat_template, tools=...).
- Output parsing: first JSON object with a "name"; accepts Falcon <tool_call>
  tags, Llama-3 "parameters", arguments as a JSON string, and strips closed
  <think> blocks. An unclosed <think> block means no call (parse_error). The
  call itself is then validated strictly.
- Tool results: the MobileLLM-R1 template (Llama-3.1 style) JSON-encodes string
  content again. HFPolicy probes the template at start and passes results as a
  dict when needed, so each template shows the result JSON once. Checked
  2026-11-03 on MobileLLM-R1-140M (dict) and Falcon-H1-0.5B-Instruct (str).
- Decoding: greedy. CONTEXT_BUDGET = 16,384 tokens (Falcon-H1 0.5B cap),
  MAX_NEW_TOKENS = 1,024 per step. Both provisional.
- Demo (2026-11-03): scripted trajectory search -> read_section -> answer on
  the real corpus and index; 3 valid steps, status answered; retriever ranked
  the gold section 15 USC 1692g first. T06 DONE (done-when: one full
  trajectory logged step by step). A real-model trajectory follows in T07.

## Working data on Hugging Face (2026-11-03)
- Code: GitHub (private). Working data: private HF dataset Rzoro/pocket-counsel-data,
  separate from Rzoro/legal-rag-suite (kept for the public task-suite release).
- Uploaded (revision 8decfdd6ee7884e0c05f27b0ac8c42b8b8cd0c72, ~184 MB): OLRC zip
  119-136, section table v0, bge-base-v0 index, T04 hand-check sheets, T05
  questions, demo run logs, dataset card with the OLRC notice. Not uploaded: xml/
  (unzipped from the zip on arrival).
- data_manifest.json pins the HF revision and every file's SHA-256 and size.
  scripts/fetch_data.py fetch downloads that revision into $PC_DATA, checks every
  file, unzips the XML, and checks all 58 XML files against the T01 tree hash.
- T01 tree hash method, found 2026-11-03: in the xml folder,
  `find . -type f -print0 | sort -z | xargs -0 sha256sum | sha256sum`, en_US
  locale (usc05A.xml sorts before usc05.xml). The manifest stores that order, so
  the check is locale-free.
- Verified: fresh fetch into an empty folder -> all files match, XML tree hash
  matches, T05 eval reproduces recall@5 fused 0.70.
- Each new upload needs Mandar's go-ahead; bump the manifest revision with it.

## T07 GPU setup (2026-11-05)
- Provider: Thunder Compute. A100 80GB, 12 vCPUs, 96 GB RAM, $1.09/hr, billed per
  minute while running (checked on the pricing page 2026-11-05). First 100 GB of
  disk per GPU included. Snapshots $0.05/GB/month. Egress free.
- Thunder has no stop. An instance runs and bills until deleted. To pause: snapshot,
  then delete, then create from the snapshot. Deleting erases the disk, so run logs
  must be pushed first. The T07 done-when reads "instance deleted", not "stopped".
- Instance software: CUDA 13.0, driver 580, PyTorch 2.9.0+cu128 preinstalled; do
  not reinstall CUDA. We keep the pin: torch 2.8.0 with cu128 wheels, in a venv with
  Python 3.11 (scripts/setup_instance.sh).
- The instance is a working machine: code goes to GitHub and data to HF from it.
  Tokens have write access, scoped to these repos: a fine-grained GitHub token for
  m-np/pocket-counsel and an HF token for Rzoro/pocket-counsel-data. They stay in
  memory (HF_TOKEN in the shell, GitHub in git's credential cache) and are never
  saved to disk, because a snapshot copies the whole disk.
- scripts/fetch_data.py push uploads the working folders, refuses a non-private
  repo, and rewrites data_manifest.json; commit the manifest with the code.
- Pins: peft 0.17.1, accelerate 1.10.1; model commits in adapters.MODEL_REVISIONS.
- LoRA target layers, one list for every size: q_proj, k_proj, v_proj, o_proj,
  gate_proj, up_proj, down_proj, in_proj. in_proj exists only in Falcon-H1 (Mamba).
  PEFT 0.17.1 refuses out_proj and conv1d on Mamba models, so those stay frozen.
  Limitation to note: the Mamba path trains on its input projection only.
- Fix: HFPolicy now places the model on the GPU when one is present, and can load
  a LoRA adapter (adapter_path).
- gpu_check.py: load, greedy generate, attach LoRA, one backward pass, per model.

## T07 result (2026-11-06)
- T07 DONE. Smallest model generated on the A100; logs pushed to HF (revision
  d7f06e8, manifest in git); Mandar deleted the instance. Instance: A100-SXM4-80GB.
- gpu_check --all: 6 of 6 sizes load at the pinned commit, generate greedily, take
  LoRA, and run one backward pass with no gradient on frozen layers. Short check:
  prompt about 900 tokens, 64 new tokens, one LoRA backward pass.
  | model          | tokens/s | peak VRAM GB | LoRA params (r=16) |
  | MobileLLM 140M | 23.0     | 0.87         | 2.8M               |
  | MobileLLM 360M | 37.6     | 1.48         | 5.3M               |
  | MobileLLM 950M | 32.7     | 3.09         | 11.6M              |
  | Falcon 0.5B    | 7.0      | 3.66         | 10.9M              |
  | Falcon 1.5B    | 8.9      | 13.26        | 15.2M              |
  | Falcon 3B      | 6.3      | 15.37        | 26.0M              |
- Agent runs, not fine-tuned, smoke items only. These are harness checks, not study
  results.
  - MobileLLM-R1-140M, 3 items: 0 of 24 steps valid; all step_limit. Steps 1 and 2
    used all 1,024 tokens inside an unclosed <think>; the cut-off text went back
    into the prompt, and from step 3 the model copied our error JSON.
  - Falcon-H1-0.5B, 1 item: 1 of 8 steps valid; step_limit. Step 1 searched and the
    gold section ranked first. Step 2 tried read_section on it with nested
    "arguments" and failed; it never read a section. Later steps gave invented
    values. It stopped by itself on every step (72 to 740 tokens).
- Open before the freeze (Nov 15):
  1. Parser leniency. CLOSED 2026-11-06, see "Parser rule" below.
  2. MAX_NEW_TOKENS (1,024): MobileLLM never closed <think> within it.
  3. Cut-off output in the prompt history: keep, or replace with a marker.
  4. Call format: the system prompt and the Falcon template show different
     formats, and the model copied tool-definition fields. Check for a conflict.
  5. Mamba fast path: Falcon ran the naive implementation ("fast path is not
     available"), so its speed above is not its best. Before use, confirm the
     fast path gives the same outputs, and pin it.

## T08 frontier baselines (decided 2026-11-06)
- Purpose: reference point for H2 and H4, plus the T08 smoke test, ceiling gate,
  closed-book probe, and ablation A3. Never used for training data.
- Primary: gpt-6.1-sol, reasoning effort medium (fixed), Responses API (required
  for tool calling on this model). $2 / $10 per 1M tokens, checked 2026-11-06 on
  OpenAI's model page. H2 and H4 are judged against this model only.
- Optional secondary: claude-opus-5-5, $4 / $20 per 1M tokens. Full test only,
  added after the sweep if the budget allows, reported as a robustness check. It
  does not judge H2. Listed now so that adding it later is not a change of plan.
- Why one primary: H2 needs one reference named before the sweep. Choosing among
  several models after seeing scores would be cherry-picking.
- Spec change (before the freeze, so not a deviation): neither provider offers a
  dated snapshot and neither model accepts temperature. Record the model ID, run
  dates, and the model name returned with each response. Frontier runs use
  provider default sampling at one fixed reasoning setting. Greedy stays for all
  small models. The frontier model is a ceiling, so decoding need not match.
- Rough full-test cost: $50 primary, $100 secondary.
- Naming the secondary baseline as a study subject is the only allowed exception
  to the rule against tool references in the repo. Pattern allowed: claude-opus-5-5.

## Parser rule (decided 2026-11-06)
- One rule for every model (scripts/adapters.py, parse_output). Remove closed <think>
  blocks; an unclosed one means no call. Decode the first JSON value in the rest.
  It must be an object with "name" and "arguments" (or "parameters") at the top
  level. Arguments may be a JSON string. Text before the object is ignored, so
  Falcon's <tool_call> tag and Llama-3 "parameters" are accepted as template formats.
- Rejected: nested or broken wrappers (never searched), a list of calls, and a call
  after another JSON object.
- Reason: the old parser searched inside broken JSON, so similar outputs passed or
  failed by accident. This rule directly affects T1 scores.
- Effect on the T07 logs: Falcon-H1-0.5B 0 of 8 parsed (was 1 of 8); MobileLLM-R1-140M
  stays 0 of 24. The logs keep what the run recorded at the time.

## T08 smoke test setup (2026-11-06)
- OpenAIPolicy (scripts/adapters.py): Responses API, same system prompt and tool
  definitions as the small models, tool_choice auto (a forced call would hide format
  failures), one call per turn, store=False, max_output_tokens 25,000 (OpenAI's
  advice; reasoning counts toward it). Reasoning items are passed back with results.
- step_log.json: optional "response" object (returned model, response ID, status,
  reasoning and cached tokens), required by the frontier pinning rule.
- Pinned openai 3.46.0.
- Smoke items: eval/t08_smoke_items.jsonl, 10 items (4 T2, 2 T3, 2 T4, 2 T5). Drafted
  with an AI assistant with no model or retriever run; gold checked in the section
  table. Smoke test only, never for training or as task items. Reviewed and
  reworded by Mandar 2026-11-06 (5 questions edited; gold unchanged).
- scripts/smoke_check.py: temporary pass/fail for T08 (status, exact claims, gold
  citations cited). Not the study metric; success_strict comes with M1.

## T08 result (2026-11-06)
- T08 DONE. gpt-6.1-sol, reasoning medium: 9 of 10 passed (needed 8). Run
  gpt-6.1-sol-20261106T071244. 32 steps, 0 invalid, model name returned on every
  step. Estimated cost $0.09 before cache discounts. Max prompt 3,011 tokens; most
  steps used per item: 5 of 8. Mean latency 1.9 s.
- Failure, s08 (T4): gold applies = no, model said conditional. Written cause: the
  reviewed question says "executive position", while the exemption covers bona fide
  executive capacity, so a job title alone does not settle it and "conditional" is
  defensible. Wording ambiguity in the item, not a harness failure.
- Finding, memory bypass: the model searched with section numbers and even answers
  ("18 USC 1341 ... 20 years", "not exceeding 1000"), and read 18 USC 1001 directly
  after search missed it (s05, s07). It relies on what it remembers, so this run
  barely tests retrieval. Small models cannot do this, so the frontier score may
  partly measure memory. The closed-book probe and ablation A3 must quantify it
  before H2 is read.
- The harness works end to end, so the T07 small-model failures are not explained
  by a broken loop. Small models still need training and the open items above.
- Cost: this run scales to very roughly $7 for 800 items, not the earlier $50. Harder
  items may cost more; update after the M1 pilot.

## Primary metric (decided 2026-11-06, Mandar)
- Primary: success_recovered. Same as success_strict, except invalid calls the model
  corrected do not fail the item. They still use up steps. Knee and H2 use it.
- success_strict is still calculated and reported beside it, with the invalid-call rate.
- Reason: the study asks about legal retrieval, and small models are expected to make
  more malformed calls; a knee on strict could measure JSON format alone.
- Decided from the design and the T07 harness runs, before any task item, trained
  model, or study result exists.

## Scope of "reliable" (decided 2026-11-06, Mandar)
- Judged on T2 to T6, and a model must pass each one. T1 stays a diagnostic.
- The average of T2 to T6 is also recorded, each type weighted equally because item
  counts differ. It is reported only and cannot make a model pass.

## Two more checks (decided 2026-11-06, Mandar)
- read_before_cite joins success_recovered and success_strict: every cited section
  needs at least one successful read_section in that run. Reading one page counts.
  T08 baseline: 11 of 11 citations read.
- search_bypass is reported, not part of success: the share of gold sections read
  without appearing in any search result. T08 baseline: 4 of 10. It measures how far
  a model relies on memory, and is read together with the closed-book probe.

## Over-abstention (decided 2026-11-06, Mandar)
- Reported beside each score, with no hard limit. Abstaining on an answerable item
  already fails that item, so a model that always abstains cannot pass T2, T3, T4,
  or T6. A tight limit could also punish a model that abstains when unsure, which
  is safer than a wrong answer. The unsupported-claim limit is the safety guard.

## T09 draft (2026-11-06)
- docs/reliable-definition-draft.md: committed, dated, marked draft, placeholders marked.
  Drafted with an AI assistant at Mandar's request. Reviewed by Mandar 2026-11-06, no
  edits. Mark A stays, and A and Y decide reliable. Numbers remain placeholders until
  the pilot. T09 DONE; M0 complete.

## M1 step 1: item schema and scoring (2026-11-06)
- schemas/v0.1/item.json: one item with split, unit, template, question, and gold.
  Gold is an answer (claims, required and optional sections), abstain, or a T1 state
  with its valid next actions.
- scripts/scoring.py: normalize, check_answer, evidence metrics, unsupported_claims,
  read_before_cite, search_bypass, success_recovered, success_strict, check_route.
  18 mutation tests: each changed answer run must fail.
- Claim matching: gold claims must match by slot; extra claims are allowed, but their
  values must be supported. condition never affects success (D11): the support check
  skips it because models paraphrase it, and condition_f1 reports it.
- Date normalization from the spec is not implemented: no slot holds a date.
- Check on real data: the T08 run scores 9 of 10 on both metrics, same as
  smoke_check.py. Mean search bypass per answerable item: 0.31.


## M1 step 2: chapter split (2026-11-06)
- eval/split_v0.json, from scripts/make_split.py, seed 20261106, built on section
  table 269bcfc1. 289 chapters: 208 train, 25 dev, 56 test. Chapter IDs only.
- Method: 70/10/20 within each title. Largest chapters first, each into the split
  furthest below its target share of sections, so one chapter cannot tilt a split.
- Section shares (train/dev/test): Title 15 70.0/10.0/20.0, Title 18 69.9/10.1/20.0,
  Title 29 67.3/13.6/19.2.
- Largest chapters: Title 29 ch18 (195) train, ch16 (97) dev, ch32 (95) test.
- Reference edges inside a split, usable by T3: train 3,717, dev 665, test 907.
  1,310 of 6,599 edges cross splits and are dropped (spec section 7, rule 2).
- Limitation: Title 29 has few chapters. Dev is one chapter (ch16), and ch32 is 69%
  of its test sections, so Title 29 results can reflect one Act. Report per title.
- T05 and T08 check questions cite some test chapters. They are never used for
  training, so this is not leakage, but they must stay out of training data.
- Reviewed and accepted by Mandar 2026-11-06, including the Title 29 limitation.

## M1 step 3: slot extraction (2026-11-06)
- scripts/extract_slots.py: narrow patterns on normalized text, one line at a time.
  Output stays outside the repo: $PC_DATA/sections/slots_v0.jsonl (holds corpus text).
- distinct_in_section counts different values of a slot in a section. T2 needs 1,
  or the question cannot have one answer.
- Rows: deadline 2,315, max_prison_years 1,148, amount_usd 1,875, max_fine_usd 248,
  min_prison_years 46.
- A random read of each slot looked correct for deadlines, fines, and prison terms.
  amount_usd is mixed: it includes thresholds and appropriations, so it needs its
  context. Items built from it need extra care. Item hand-checks remain the real test.

## M1 step 4a: T2 question subjects (2026-11-06)
- Three sample rounds reviewed by Mandar (20, 20, 10 questions, train and dev only):
  $PC_DATA/items/t2_sample_*.md.
- Round 1 (subject = section heading): generic headings were ambiguous. "Criminal
  penalties" is the heading of 5 sections with 6 different maximum prison terms;
  "Penalties" of 17 sections with 13 different fines. Deadlines did not name the
  event they count from.
- Uniqueness gate (scripts/subjects.py): the agent sees only the question and searches
  the whole corpus, so a subject must point to one section. Allowed subjects:
  1. the section heading alone, if specific and no other usable section shares it;
  2. the chapter name alone, if no other section in the chapter has this slot
     (deadlines: this event).
  Otherwise the item is dropped. Heading plus chapter was tried in round 3 and
  removed: questions must not say "section", "chapter", or "under the law on"
  (Mandar). Dropping it costs 29 items.
- Chapter names: scripts/build_units.py writes $PC_DATA/sections/units_v0.json, kept
  apart from the section table so its hash in the split does not change. Proper names
  are restored from a fixed list; a capital-letter vote gave wrong forms.
- extract_slots.py changes:
  - max_fine_usd is criminal fines only. Civil penalties go to amount_usd (round 1:
    a per-day civil penalty on state agencies was read as a fine).
  - lead: the lead-in lines a value sits under ("after the earlier of—").
  - Deadlines: anchor (the event), anchor_prep, fixed_date. Dropped: no event (103),
    fixed date such as "after September 26, 1973" or "date of enactment" (188),
    event that points back ("such", "said", "thereof", "subparagraph") or is long (98).
- Templates follow Mandar's round-2 rewrites: short, only as specific as needed.
  Example: "How long can a person be imprisoned for {heading}?", "What is the maximum
  prison term for {chapter}?", "What is the time limit after {event} for {heading}?"
- Supply after the gates (slot rows; train/dev/test): prison 328/82/119,
  fine 54/6/23, deadline 120/24/33. Total 502/112/175.
- Open:
  - Train has about 500 unique T2 items against 1,500 planned trajectories. Either
    repeat values across templates or plan a smaller T2 set. Decide in M2.
  - Dev has 6 fines, so dev results for fines alone carry little weight.
  - Headings that are topics, not offenses ("lending, credit and insurance
    institutions"), read oddly in "fine for ..." questions. Mandar accepted them.
  - Penalties nested deep in a section (an attorney-fee rule inside "Mandatory
    restitution") pass the gate. Mandar accepted them.

## M1 step 4b: T2 template bank (2026-11-06)
- eval/templates_t2_v0.json: 15 templates, 5 per slot (prison, fine, deadline).
  5 held out (33%), used only for test items: prison.4, prison.5, fine.5,
  deadline.4, deadline.5. Held-out templates change the sentence shape ("For {s}, ...",
  "Regarding {s}, ..."), not only a word.
- One list per slot, not per subject kind: the same wording works with a heading
  ("for war crimes") and a chapter name ("for riots").
- No "how many years" in prison templates: some gold answers are "life".
- Reviewed by Mandar 2026-11-06: all 15 GOOD. Chapter subjects kept for all slots,
  although some chapter names are topics ("household refrigerators").
- Fixes from the review sheet: subjects are cut at the first ";" and uniqueness is
  checked on the cut text; US state and territory names keep their capitals.
- Supply (train/dev/test): 500/112/175.

## M1 step 4c: T2 generator and oracle gate (2026-11-06)
- scripts/gen_items.py t2: one item per (section, slot) with one value in the section
  that passes the subject gate. A value found on two lines of a section gives one item.
  Train and dev use in-template wordings only; test draws from all 15 templates, so
  test has both in-template and held-out-template items. Every item is checked
  against item.json. Item IDs are a hash of section and slot, so they are stable.
- Output: $PC_DATA/items/t2_v0.jsonl. 714 items: train 462, dev 95, test 157
  (prison 483, fine 71, deadline 160). 54 test items use a held-out template.
- scripts/oracle.py: searches with the question, reads the page of the gold section
  that holds the value, answers with gold claims and citations. It runs through the
  real environment, retriever, logger, and scorer.
- Gate result: 714/714 on success_recovered and success_strict.
- Side result: for 67/714 items (9.4%) the gold section is not in the top 5 for the
  question itself. This is a first view of retrieval difficulty for T2.

## M1 step 5: T6 folded into T2; T5 generator (2026-11-06)
- T6 as specified (cross-chapter section pairs with high text overlap) does not work
  on this corpus: 112 pairs with 5-word-shingle containment >= 0.5, 11 in test, mostly
  "Separability" boilerplate, and none with the same slot and different values.
- Distraction comes from search instead: 124/157 T2 test items have a section in the
  top 5 with the same slot and a different value.
- Decision (Mandar): T6 is folded into T2 as a tagged subset. "Reliable" is judged on
  T2 to T5. Spec, reliable-definition draft, and item.json updated. Test totals:
  700 target, 480 minimum. Hand-check of T3 to T5: about 350 items, 12 hours.
- scripts/tag_distractors.py adds distractors and distractor_above_gold to T2 items.
  Test: 124 with a distractor, 26 with one above gold or the gold not in the top 5.
  The hard subset is small, so its interval will be wide.
- T5 kind A (out of corpus): T2 templates (heading subjects only) filled from sections
  of the 50 titles outside the corpus (appendices skipped). Parsed with
  build_sections.py --drop-duplicates (7 duplicate section numbers) into
  $PC_DATA/sections/outside_v0.jsonl. Kept only if:
  - the heading is not a corpus heading;
  - the heading has a rare word, one used in at most 2 corpus sections. Without this
    rule, generic headings ("failure to file or filing false reports") got through,
    and 29 USC 439 answers them. With "never used", only 31 test items were left;
  - a deadline event has at most 8 words;
  - no top-5 corpus search hit has a similar heading (word Jaccard >= 0.5).
  Kind A is split 70/10/20 by title, so a title gives items to one split only.
- T5 kind B (near miss): the minimum prison term of a corpus section that states only
  a maximum. Excluded: sections with a minimum slot, "not less than", "mandatory",
  "minimum", "for life", or "death". Templates: eval/templates_t5_v0.json (5, 2 held
  out; draft until Mandar's review).
- Scoring rule (Mandar): for kind B the gold is abstain (reason detail_absent). An
  answer of "no minimum" or 0 counts as wrong.
- Supply: kind A 201/29/58, kind B 337/67/130 (train/dev/test). Oracle 822/822.
- T2 regenerated after a casing fix (headings that start with a proper name or an
  acronym keep their capitals): 13 questions changed, item IDs unchanged.
  Oracle 714/714.
- Reviewed by Mandar 2026-11-06: $PC_DATA/items/t5_sample_20.md, 20/20 GOOD
  (train and dev only). The sample used only in-template wordings; held-out
  t5b.min.4 and t5b.min.5 are first seen in the test hand-check.

## M1 step 6: T3 generator (2026-11-07)

- Decision (Mandar): option 1. Chaining supply was too small to carry T3: 18 USC 3571
  sits in a train chapter, so "fined under this title" chains give train items only;
  29 USC 216 has two values, so chains through it are dropped; generic cross-references
  are noise. Comparison is the main family. The spec's T3 row is updated.
- Compare: two sections of one chapter, with heading subjects and different values. The
  gold is the larger value and both sections are required. Deadlines are compared only
  inside one chapter, and "life" ranks above any number of years.
- Subjects are quoted in compare questions: headings contain "and" and "or", so two
  unquoted headings read as one phrase.
- CMP_MAX_USES = 3: one section appears in at most 3 items. 2 gave 87 test items, below
  the minimum of 100. 4 gives 157, but one section would count in 4 items. Items that
  share a section are not independent, so intervals will be a little too narrow.
- Ref: penalty by reference (A is punished as provided in B). Uses the T2 templates.
  Only 2 items exist, both train.
- Finechain (train only): the offense says "fined under this title". All prison values
  above 1 year or life gives 250,000; all equal to 1 year gives 100,000. Skipped if the
  text mentions death or the section has a fine or amount slot. Required: the section,
  18 USC 3571, 18 USC 3559. The wording excludes 3571(d) gain/loss fines and says
  "an individual". Spec rule 2 drops chains whose parts fall in different splits.
- Oracle change: a multi-section item now searches once per required section, by
  heading, then reads it. Searching with the question failed the strict metric on
  questions over the 300-character query limit. T2 and T5 still pass (714/714, 822/822).
- Supply: compare 351/91/127 (test: prison 114, fine 9, deadline 4), ref 2/0/0,
  finechain 218/0/0. Oracle 789/789 on both metrics, bypass 6/789. Test is 127: above
  the minimum of 100, below the target of 150.
- Limit: T2 and T3 share sections, and T3 test is almost all prison terms.
- Reviewed by Mandar 2026-11-07: $PC_DATA/items/t3_sample_10.md, 10/10 GOOD (compare
  prison 5, ref 2, finechain 3; all train). Sample links moved to Cornell and GovInfo
  after the OLRC section links failed. Not yet sampled: compare fine and deadline
  wordings (76 items: 63 train and dev, 13 test). Held-out wordings are first seen in the test
  hand-check.

## M1 step 6 amendment: fine golds and deadline comparisons (2026-11-07)

Replaces the compare rule and the supply in M1 step 6. Decisions by Mandar, after a
second sample showed 18 USC 248's gold was wrong.
- A fine item is dropped from T2, T3 compare, and T3 ref if its section also says
  "fined under this title" or "in accordance with this title", or gives a formula
  ("$250,000 or 3 times the value", "the greater of"). The stated amount is then not
  the section's ceiling. 18 USC 248: $10,000 is only a carve-out for nonviolent
  obstruction.
- Deadline comparisons are removed (50 items). "Within 180 days of" is often a look-back
  test, not a limit, and limits before and after an event do not compare.
- Fine wording now says the stated fine, in T2 and T3 compare. 18 USC 3571 sets the fine
  at the greatest of the offense's own amount and the class amount, so the real ceiling
  can be above the stated amount. Golds stay as stated. The finechain family stays.
- T5 kind A reuses T2 templates, so T5 was regenerated with the new wording. Otherwise
  the old wording would signal abstain. 63 questions changed; no items added or removed.
- T2 loses 13 items (test 157 to 156, train 462 to 450).
- Finechain also accepts "fined in accordance with this title": 224 items (was 218).
- Supply (train/dev/test): T2 450/95/156. T3 compare 306/80/119 (test: prison 112,
  fine 7), ref 2/0/0, finechain 224/0/0. T5 unchanged. T3 test is 119: above the minimum
  of 100, below the target of 150.
- Oracle: T2 701/701, T3 731/731, T5 822/822 on both metrics. T2 test: 123 with a
  distractor, 26 hard.
- Still open: some kept fine amounts are one narrow rule in a long section (15 USC 78u,
  15 USC 1264, 18 USC 922, 18 USC 3056). Hand-check all T2 fine test items (19).
- Stated-fine wordings pending review: $PC_DATA/items/fine_sample_6.md. Template files
  stay draft until then.
- Reviewed by Mandar 2026-11-07: $PC_DATA/items/fine_sample_6.md, 6/6 items GOOD. Mandar's
  rewrite of row 3 adds a question-first wording: t3.cmp.fine.4, and t3.cmp.prison.6 in
  the same shape (both in-template; held-out share of compare is now 3 of 10).
  t2.fine.4 replaced ("What is the largest stated fine, in dollars, for {s}?"). Part A
  wordings were left unmarked, so the template files stay draft.

## Train size (decided 2026-11-07, Mandar)

- Target 8,000 to 10,000 training trajectories, up from about 4,400, as nested subsets of
  about 2,000, 4,000, and 8,000. The M2 two-size slice picks the final size: the smallest
  subset after which the score stops rising. Evidence for 8,000 does not exist yet.
- Today's 1,520 train items come from about 1,200 distinct facts, so growth is mostly
  repeats. Expected sources: T2 about 2,250 (5 wordings per fact), T3 compare about 3,000
  (title-wide pairs; 1,452 at 10 uses per section, 6,827 at 50; 3,000 is an estimate),
  finechain and ref about 675, T5 about 1,600, T4 about 800 (not built).
- Risk: models memorize wordings. The held-out templates measure this.
- Built after T4, so T4 supply enters the same subsets. Train-only templates need review.
- If the 8,000 curve is still rising, the next source is real new facts: 1,203 unused
  amount_usd train rows and the train deadline rows the anchor rules filter out. Both
  need cleaning and review.
- Part A wordings approved by Mandar 2026-11-07. Template versions: T2 0.2, T3 0.1.

## M1 step 7: T4 generator, first version (2026-11-07)

- Design approved by Mandar: one section whose prison term changes with a condition, one
  item per case, same template within a section. scripts/conditions.py has three
  families: threshold, harm, repeat. Templates: eval/templates_t4_v0.json (6, 2 held
  out; draft). Required: the one section. The spec's rule and exception IDs do not fit:
  nearly all exceptions sit inside one section.
- Left out: yes/no "does not apply" questions, deadline "unless" clauses with no second
  value, and a third family for except/unless values (5 train sections, 0 dev or test).
- All dev and test items were checked against the section text. That found three errors
  from the first relaxed rule, now fixed: 18 USC 1170 (1 year and 1 day), 18 USC 1365
  (repeat rule covers one offense), 18 USC 1033 (threshold covers part of the section).
- Mandar's limit: at most 15 minutes of review for T4, no hand-writing by Mandar.
- Supply: 72/1/17 (train/dev/test), from 41, 1, and 9 sections. Oracle 90/90. Test is far
  below the minimum of 80 and rests on 9 sections. Open: how to close the gap.

## M1 step 7 amendment: drafted T4 items (2026-11-07)

Decided by Mandar: option A. T4 stays a pass/fail capability. Replaces "Open: how to close
the gap" above.
- Claude drafted 112 dev and test items from the statute text (74 test, 38 dev), held in
  $PC_DATA/items/t4_hand_draft_v0.jsonl. Template t4.hand. Test items are marked held-out, because their wording is new; dev items are not.
- scripts/check_t4_hand.py rejects an item whose quote is not in its section or is also
  in another section. It found 2 shared-text items (15 USC 1312, with 15 USC 57b-1) that
  were dropped. It proves the quote exists, not that the gold reads it correctly.
- Counts with the generated items ($PC_DATA/items/t4_all_v0.jsonl): 72/39/91 from 40 test
  and 19 dev sections. Oracle 202/202. Drafted test items: 31 yes, 35 no, 8 values.
- Why this is weaker: Mandar reviews a 10-item sample (15 minutes), not every test item, and
  the author of the golds is a model. Mandar's limit covers T4 only; the T3 and T5 test
  hand-checks stay in the spec.
- Disclosure: claude-opus-5-5 must not be scored on T4, or the overlap must be stated.
- Train stays at 72 generated items, against 800 planned. No drafted item is in train.
- Reviewed by Mandar 2026-11-07: $PC_DATA/items/t4_sample_10.md, 10/10 GOOD. All 10 were
  drafted items. No generated T4 item or T4 template wording has been reviewed yet.
- T4 train expanded from 72 to 300 items (Mandar): each of the 72 cases in the 4 shared
  wordings (288), plus 12 cases in train-only t4.train.1. Same 72 cases, so no new facts.
  Dev and test are byte-identical to before. Totals 300/39/91, oracle 430/430.
- T4 template wordings approved by Mandar 2026-11-07 (7 of 7). Template version 0.1.
  Generated T4 items themselves were checked by Claude against the text for dev and test;
  no generated train item was sampled.

## M1 step 8: full train set and nested subsets (2026-11-07)

- 10 train-only wordings approved by Mandar 2026-11-07: T2 prison 2, fine 1, deadline 2;
  T3 compare prison 2, fine 2; T5 kind B 1. Template versions: T2 0.3, T3 0.2, T5 0.2.
- `gen_items.py train` writes $PC_DATA/items/train_v0.jsonl and train_subsets_v0.json.
  Dev, test, and the 1,820 base train items are unchanged: train-only wordings never
  enter a base draw. Checked by regenerating T2 to T5 (T3, T4, T5 byte-identical; T2
  identical apart from the distractor tags added later).
- Sources: each base train item in all its train wordings (T2, ref, finechain, T5 A and B;
  T4 as before); base compare pairs keep one wording; T3 compare adds 2,112 pairs across
  a title, each section in at most 15 such pairs.
- Total 8,003: T2 2,250; T3 3,100 (compare 2,418, finechain 672, ref 10); T4 300;
  T5 2,353 (A 1,005, B 1,348). Shares: T2 28%, T3 39% (compare 30%), T4 4%, T5 29%.
- Differs from the plan: T5 is 2,353, not about 1,600; T4 is 300, not 800. T5's share
  (29%) is close to its share of test (34%), so it was not cut.
- T5 kind A also gets the train-only T2 wordings, so no wording appears only on
  answerable questions.
- Subsets: nested 2,000 / 4,000 / 8,000 with the type shares of the full set. Base items
  come first, then new compare pairs, then extra wordings, so small subsets hold more
  distinct facts. The 8,000 subset is nearly the whole set; there is no 10,000 subset.
- Every required section of every train item is in a train chapter. No duplicate questions.
- Oracle 8,003/8,003 (success_recovered and success_strict). Search did not show the gold
  section for 214 items (oracle bypass); those items still pass because the oracle reads it.

## M1 step 9: T1 valid next actions (decided 2026-11-07, Mandar)

Spec section 6, step 6 asks for the valid set in writing before the freeze. A T1 item is
an oracle trajectory of a dev or test item cut after some step; the model makes one call.
It passes if the tool name is in the valid set and, for a read, the section is listed
(scoring.check_route). Query text and answer content are not checked.

| State | Valid next calls |
|---|---|
| S0 start, question only | search |
| S1 answerable, last search shows a needed section, nothing read yet | search; read any section shown so far |
| S2 answerable, last search shows no needed section, nothing read yet | search; read any section shown so far |
| S3 every needed section read | answer_with_citations only |
| S4 multi-section, one read, another still needed | search; read a needed, unread section shown so far |
| S5 unanswerable (T5), after the search | abstain; search; read any section shown so far |

- Lenient on S1, S2, and S5 (Mandar): any sensible call passes. T1 is a diagnostic.
- Strict on S3: once the needed text is read, only answering passes. A further search
  wastes steps under the 8-step limit.
- Counts: test 200 states from test items, dev 50 from dev items. Mix: S0 15%, S1 25%,
  S2 10%, S3 25%, S4 10%, S5 15%. At most one state per source item.
- No separate T1 train items: every prefix of the train trajectories already teaches
  the next call ("derived from all training trajectories").
- Amendment (Mandar, 2026-11-07, after the 10-state sample): near-miss items (T5 kind B)
  name their section in gold.read_first. The oracle searches, reads that section (the page
  with the stated maximum), then abstains with reason detail_absent. Before, it abstained
  right after the search, so 1,348 train trajectories taught "a minimum-term question
  means abstain" without reading. T1 splits S5: S5 out of corpus (as above); S6 near
  miss, section not read: search or read, not abstain; S7 near miss, section read:
  abstain only. Mix: S0 15%, S1 20%, S2 10%, S3 20%, S4 10%, S5 10%, S6 5%, S7 10%.
  Scoring does not use read_first: a model that abstains without reading still passes T5.
- Reviewed by Mandar 2026-11-07: $PC_DATA/items/t1_sample_10.md, 9 GOOD, 1 FIX. The FIX
  (18 USC 2387 vs 2382) was the review sheet: it showed the gold as "10 from both
  sections"; the item itself is right (10 vs 7, gold 10). Valid sets: 10/10 accepted.

## M1 step 10: leakage checks, rules 3 and 4 (2026-11-07)

- Rule 3 was broken. Train trajectories searched the whole corpus, so 4,537 of 8,003
  showed a test snippet and 2,655 a dev snippet (283 test and 173 dev sections).
- Fix: training trajectories search train chapters only (`oracle.py --train SPLIT.json`,
  `Retriever.restrict`). Ranks are taken within train sections; BM25 word weights still
  come from the whole corpus (counts, not text). Eval runs keep the full index. M2 must
  build its training data with --train.
- After: 0 test and 0 dev sections in train tool results. Oracle 8,003/8,003; search
  bypass 177 (was 214).
- Rule 4 (`scripts/leak_check.py`, report in $PC_DATA/items/leak_report_v0.txt), train
  text = train questions + all train tool results:
  - Test questions: 18 of 753 share a 13-gram with train, longest 15 words, all template
    wording plus a common phrase ("... the united states which carries the longer ...").
  - Test section text: 293 of 889 sections share a 13-gram; largest share 0.77
    (18 USC 175c); longest run 291 words. Cause: the Code repeats text across Acts
    (18 USC 175c and 2332g; 15 USC 78u-3, 80a-9, 80b-3 cease-and-desist sections).
  - Gold check: 5 of 365 test answer items have the gold span, with 12 words each side,
    repeated in train text, each from a section with another heading: t2-147abd190649
    (18 USC 175c, as 2332g), and t2-48f9b5c43776, t3-09885575a479, t3-2cf493d12d91,
    t3-3b513b0cb821 (18 USC 34, as 1716). Kept: using it needs the link from the test
    heading to the train section, which training never shows. Report them in the paper.
- Closed-book probe (rule 5) not run yet: it needs the paid API.

## Open settings before the freeze, closed (decided 2026-11-07, Mandar)

Closes T07 open items 2 to 5 and the held-out pass rule. Training targets are bare JSON
calls with no <think> text, so these rules mostly decide what happens when a step fails.
1. Token limit: MAX_NEW_TOKENS stays 1,024 for every model (longest gold call is about
   200 tokens). A step that hits it without a call is an invalid step. Report the rate.
2. Cut-off output: a step that hits the limit with no parsable call goes back into the
   history as "[output cut off at 1024 tokens]" (adapters.history_text), then the usual
   error result. Other invalid outputs stay word for word. The step log keeps the raw text.
3. Call format: training targets use only the system-prompt JSON
   {"name": ..., "arguments": ...}, for every family; tool definitions still go through
   each chat template. At M2 setup, render one training example per family and check the
   template adds no second call format.
4. Mamba fast path: in the first M2 GPU session, install the kernels at pinned versions
   and run the 20 pilot items both ways, greedy. Accept if the parsed calls match on all
   20; otherwise use the naive path with batched generation and log it in deviations.md.
   Reason: the naive path runs at 7 to 9 tokens/s, about 10 hours per full test pass per
   Falcon size.
5. Held-out pass rule: pass is judged on all test items of a type together (as in the
   reliable draft). In-template and held-out scores are reported side by side; a
   held-out score more than 10 points below in-template is flagged as template learning
   in the paper, without changing the pass. Held-out test items: T2 54, T3 35, T4 86 of 91,
   T5 69; 35 items give about +-15 points, too wide for a separate pass mark. T4 has no
   in-template comparison (drafted items are held-out).

Why dev and test stay small next to train: the 70/10/20 split is by chapter. Base items
are 1,820 / 314 / 553 (68/12/20). Only train is expanded with rewordings and extra pairs;
rewordings in eval would add count, not independent evidence.

## T5 test cut to 100 (decided 2026-11-07, Mandar)

- T5 test kept a seeded sample of 50 items per kind (gen_items.cap_test, seed +6):
  kind A 58 -> 50, kind B 130 -> 50. Matches the spec target (100 = 50 A + 50 B).
  Reason: every T5 test item is hand-checked; this saves 88 checks. Dev and train
  unchanged; the kept items are byte-identical to before.
- T1 regenerated so no state comes from a dropped item. Test 200 and dev 50, same mix.
  The T1 sample Mandar reviewed checked the valid-set rules, which did not change.
- Test totals now: T1 200, T2 156, T3 118, T4 91, T5 100 (665). Hand-check load:
  T3 118 + T5 100 + T2 fine 19 = 237.

## M1 step 11: floor gate (a) and its fixes (decided 2026-11-07, Mandar: A + B + C)

- scripts/floor.py: BM25 top-1, read it, answer with the first value of the asked slot
  found by the slot extractor (the asked slot is given), cite that section; abstain if
  none. Test split, success_recovered: T2 no-distractor 0.82 (130), T2 distractor-above-gold
  0.08 (26), T3 0.00, T4 0.10, T5 A 0.58, T5 B 0.98. Fails the gate on T2 and T5.
- Cause: the baseline uses the extractor that made the golds; T2 questions hold the
  heading word for word and the section has one value; every T5 B item asks a minimum
  and no answerable minimum item exists (only 5 test sections state one).
- A: keep the items; report the floor as a reference line for every type, and state
  the shared extractor. Size conclusions lean on T3, T4, and T2 with a distractor.
- B: 88 T2 test items with a paraphrased subject (Claude drafted the subject only;
  scripts/para_t2.py rejects any reuse of the old subject's content words). Template
  t2.para, held-out, own subset, not in the T2 pass. $PC_DATA/items/t2_para_v0.jsonl.
  Floor on them 0.02 vs 0.81 on the same 88 originals; oracle 88/88. The fused search
  shows the gold in the top 5 for only 18 of 88, so the pilot must show they are
  answerable. claude-opus-5-5 must not be scored on them, or the overlap is disclosed.
  12 of the 100 sampled were skipped because the original question is vague or broken.
- C: T5 B results are reported next to the score of the rule "minimum asked -> abstain",
  and the shortcut is stated.
- Found while drafting: some T2 test questions are vague or broken (the hand-check
  must catch these): "fine for penalties for violations" (t2-99852f9926cd), a heading
  with a note glued on (t2-9b4b46e2234f, 18 USC 1303), an event cut at "the later of-"
  (t2-d6af7f479977), and generic subjects such as "required terms in orders",
  "suspension or termination", "membership of the Council", "title records".
- Paraphrase sample reviewed by Mandar 2026-11-07: $PC_DATA/items/t2_para_sample_10.md,
  9 GOOD, 1 FIX. The FIX (18 USC 1022, "should be 10 years") was the sheet showing a bare
  "10"; the gold is max_prison_years 10. Review sheets now show units.

## M1 step 12: vague and broken question subjects dropped (decided 2026-11-07, Mandar)

- Subjects.vague (scripts/subjects.py), checked in every generator after the wording
  draw, so a drop changes no other item's wording. A question is dropped when:
  - its heading subject has no topic word: every content word is procedural
    ("Penalties for violations", "Powers of Council", "Required terms in orders");
  - 2 or more other headings contain all its words ("Sexual abuse" is inside
    "Aggravated sexual abuse" and "Sexual abuse of a minor"; "Financial transactions");
  - the heading has an editorial note glued on (18 USC 1303 "... Section catchline ...");
  - a deadline event is cut off ("after the later of-").
- A word-frequency rule was tried first and rejected: it dropped 152 of 701 T2 items,
  including specific offenses ("Bank fraud", "War crimes", "Conspiracy to murder").
- Not caught, left to the hand-check: "Certification and accreditation", "Offenses
  resulting in death", "Registration with the Board", "Transportation generally".
- Dropped (train/dev/test): T2 24/6/14, T3 14/5/7, T4 14/0/0, T5 7/2/0. One paraphrase
  lost its source ("Sexual abuse"): 87 paraphrased items remain.
- T5 test cap now ranks by a hash of the item ID, so a drop elsewhere changes no other
  choice. This re-picked 33 of the 100 T5 test items once (no hand-check had started).
- Train: CMP_TITLE_MAX_USES 15 -> 18 to stay above 8,000 (15 gave 7,717). Train 8,121:
  T2 2,130; T3 3,370 (compare 2,697 = 33%); T4 296; T5 2,325. Subsets 2K/4K/8K rebuilt.
- T1 now also draws from the paraphrased items: only 14 test S2 states were left.
- Counts (train/dev/test): T1 0/50/200, T2 426/89/142 (+87 paraphrased test), T3
  518/79/111, T4 296/39/91, T5 531/94/100. Test T2-T5: 444 (+87). Hand-check load:
  T3 111 + T5 100 + T2 fine.
- After the drop: oracle dev/test 832/832 (incl. paraphrased), train 8,121/8,121 with
  train-only search; rule 3 still 0. Floor (a): T2 no-distractor 0.82 (125), T2
  distractor 0.06 (17), T3 0.00, T4 0.10, T5 A 0.58, T5 B 0.98, paraphrased 0.02 (87).

## M1 step 13: frontier pilot, ceiling gate, closed-book probe (2026-11-08)

Paid runs approved by Mandar 2026-11-07. gpt-6.1-sol, reasoning medium, Responses API.
Price checked on the run date: $2 / $10 per 1M tokens ($0.10 cached input), unchanged.
Total spent $5.95. Logs in $PC_DATA/runs/.
- Pilot (agent, 100 items: 20 per type from dev, 10+10 T5, 20 paraphrased from test),
  $1.10 (scripts/score_run.py), success_recovered / strict / mean steps:
  T2 0.95/0.95/3.2, T2 para 0.80/0.75/3.3, T3 0.90/0.90/4.2, T4 0.95/0.75/4.0,
  T5 A 1.00/1.00/3.9, T5 B 0.10/0.10/3.1. No run hit the 8-step limit; the
  paraphrased items are answerable with our search.
- T5 B: in 9 of 10 the model read the right section and answered "min_prison_years 0,
  no mandatory minimum is stated". That is correct and supported; the gold allows only
  abstain. Open decision (options A/B/C in the session; A recommended).
- Ceiling gate (gold sections given, scripts/frontier_probe.py ceiling), test, 531 items.
  Run 1 ($1.50) used only the first line of the system prompt; the model cited
  subsections ("18 USC 1531(a)") and failed. Run 2 ($1.61), full prompt:
  T2 0.93, T2 para 0.92, T3 0.66, T4 0.76, T5 A 0.98, T5 B 0.80. Gate fails on T3 and T4.
  Causes: a defined_term claim holding the heading is "unsupported" (support text has
  no heading); two claims of one slot (scorer reads the last); amount_usd vs
  max_fine_usd on civil penalties; "conditional" on some drafted yes/no T4 items; and a
  few vague T2 items. Proposed fixes pending Mandar.
- Closed-book probe (question only), test: value right T2 0.83, T2 para 0.83, T3 0.77,
  T4 0.91; abstained T5 A 0.76, T5 B 0.20 ($1.74). Guess baseline (most common value
  per slot): T2 0.26, T2 para 0.31, T3 0.28, T4 0.47. The frontier model knows most of
  these penalties from memory. Consequence for H2: the frontier agent score is partly
  memory. Open decision before the freeze: how X is read (reliable draft, section 6).

## M1 step 14: ceiling fixes, near-miss labels, X (decided 2026-11-08, Mandar)

- Support text includes the section heading (scoring.support_texts): the model sees it,
  and a claim may quote it. All scorers use it.
- The answer tool says "One claim per slot: the value that answers the question."
- amount_usd and max_fine_usd match each other (scoring.SAME_SLOT).
- T5 kind B: "min_prison_years 0" is also correct, if the near-miss section was read and
  is cited and the other claims are supported (scoring.near_miss_answer). Abstain stays
  correct. T1 S7 accepts answer_with_citations too. The oracle still abstains.
- X (relative to the frontier) is reported, not used to judge: the frontier agent score
  is partly memory. Reported on all test items and, secondary, on items the frontier
  fails closed-book. Reliable = A and Y (reliable-definition-draft.md). H2's wording in
  CLAUDE.md and the pre-registration still names X: Mandar to revise.
- Rescored without new calls: pilot T5 B 0.10 -> 1.00; ceiling run 2 T3 0.66 -> 0.88,
  T4 0.76 -> 0.78, T5 B 0.80 (unchanged). T1 regenerated (S7 valid sets only).

## M1 step 15: model pre-screen for the hand-check (decided 2026-11-08, Mandar)

- Judge: claude-fable-5-1, effort high, structured output GOOD / SUSPECT with a reason and
  a quote (scripts/judge_items.py). Chosen as the strongest model available that is not a
  study subject: gpt-6.1-sol (primary) and claude-opus-5-5 (secondary) are baselines and
  must not grade the test. No refusal fallback, since a fallback could route to
  claude-opus-5-5; a refusal counts as SUSPECT. Mandar allowed naming this model ID in the
  repo, as the pre-screen judge (exception to the no-tool-reference rule, like the
  secondary baseline). anthropic==2.6.0 pinned.
- Scope: the hand-check items of T2 (25% sample plus every fine item), T3 and T5 (all
  test items). T1 is checked by Mandar alone (rule-based valid sets).
- Mandar reviews every SUSPECT item plus a seeded 20% of GOOD items per type; the GOOD
  sample measures what the judge misses. The reported hand-check error rate comes from
  Mandar's review. The paper must state that a model pre-screened the items. Caveat:
  Claude wrote the generator code, so the judge is not fully independent of the items.
- Spec change before the freeze (not a deviation): section 5 asked for 100% of T3 and
  T5 by hand.
- Ceiling run 3 ($1.59), with "one claim per slot" and the step-14 scorer (near-miss
  scoring fixed in frontier_probe.score): T2 0.94, T2 para 0.94, T3 0.95, T4 0.81,
  T5 A 0.98, T5 B 1.00. T4 fails: 12 of 17 add a free-text defined_term claim that
  paraphrases the section (unsupported), 5 answer "conditional" on yes/no items. Open:
  whether free-text slots (defined_term, like condition) skip the support check.
- Judge run (M1 step 15) stopped at 179 of 261 items: the Anthropic account ran out of
  credit (HTTP 400, credit balance too low). $4.86 spent. T2 42 GOOD / 8 SUSPECT, T3 107 /
  4, T5 A 18 / 0; T5 A (32 left), T5 B (50), and judge-all (every dev and test item,
  T4 and paraphrased included) wait for credit. Resume skips judged items.
- Paid spend so far: OpenAI $9.15 (pilot 1.10, ceiling 1.50 + 1.61 + 1.59, closed-book
  1.74), Anthropic $4.86.
- defined_term skips the support check, like condition (Mandar, 2026-11-08): models add it
  as a paraphrased extra claim. No item has defined_term as its gold slot. Cost: mark Y no
  longer counts an invented definition given as an extra claim. Ceiling run 3 rescored:
  T2 0.94, T2 para 0.94, T3 0.95, T4 0.87, T5 A 0.98, T5 B 1.00. T4's remaining misses are
  "conditional" answers on drafted yes/no items, for the judge and Mandar to check.
- The Anthropic API key in the shell reported no credit although the Console shows $25;
  Mandar to check the key's organization, workspace limits, and the credit type. Every
  judge run now needs Mandar's go-ahead first (item count, estimate, hard cap).
- Judge run 2 (judge-all, approved by Mandar, cap $25): all 832 dev and test items, $20.27
  (Anthropic total $25.13). SUSPECT 62: T2 30 (test 19, dev 11), T2 para 14, T3 7 (test 4,
  dev 3), T4 6 (test 2, dev 4), T5 A 5, T5 B 0. Systematic causes seen:
  1. fines that differ by offender type (Sherman Act: $100,000,000 corporation, $1,000,000
     other person; 18 USC 225: individual vs organization), where the extractor found one;
  2. an aggravated penalty the extractor missed (18 USC 1368: 1 year, or 10 if the animal
     is disabled), which breaks 3 T3 test comparisons;
  3. chapter-name subjects too broad ("fair labor standards", "firearms", "securities
     exchanges");
  4. several values for one subject (drive-by shooting: 25 years or life).
  One judge limit: sections longer than 24,000 characters were cut (18 USC 922).
- Review sheet for Mandar (test only): $PC_DATA/items/handcheck/handcheck_review.md, 143
  items = 44 SUSPECT + 99 GOOD (20% per type).

## M1 step 16: fixes from the judge pre-screen (decided 2026-11-08, Mandar)

- Extractor: count-only values (extract_slots.extra_values) make a section ambiguous
  without becoming gold: a second fine by offender type ("$100,000,000 if a corporation,
  or, if any other person, $1,000,000"; individual vs organization) and a prison maximum
  in other wording ("the maximum term of imprisonment shall be 10 years"; "a term of no
  more than 25 years"). Fixes 15 USC 1, 18 USC 225, 18 USC 1368, 18 USC 36 and the like.
- All chapter-name subjects dropped (Subjects.vague): "fair labor standards", "firearms".
- Every item draw is now seeded by the item's own key (gen_items.keyed); before, one
  shared stream meant a row dropped before its draw changed later items' wording (395
  T2 questions moved). This changed wordings once; from now on a drop changes no other
  item. T3 compare orders pairs by a hash of the pair. Train subsets keyed the same way.
- T1: if dev or test has too few S2 states, S1 takes the gap (dev: S2 3, S1 12).
- Train: CMP_TITLE_MAX_USES 18 -> 20 (18 gave 7,893). Train 8,151: T2 1,950; T3 3,625
  (compare 2,952 = 36%); T4 296; T5 2,280.
- Counts (train/dev/test): T1 0/50/200, T2 390/82/125 (+77 paraphrased test), T3
  525/77/107 (test all prison terms), T4 296/39/91, T5 520/91/100.
- Checks: oracle dev/test 789/789, train 8,151/8,151 (train-only search); rule 3 still 0.
  Floor (a): T2 no-distractor 0.82 (114), T2 distractor 0.09 (11), T3 0.00, T4 0.11,
  T5 A 0.54, T5 B 0.98.
- Judge coverage: 158 current dev/test items are new since the judge ran (T3 test 83,
  T3 dev 71, T5 test 4); the review sheet covers judged test items (101 = 21 SUSPECT +
  80 GOOD sample). Judging the 158 needs Mandar's go-ahead.
- Judge run 3 (approved by Mandar, cap $6): the 158 new items, $3.11 (Anthropic total
  $28.24). All 789 current dev/test items are judged. New T3 test pairs: 0 SUSPECT.
  T3 dev: 3 SUSPECT, all 18 USC 506 (subsection (b): "3 times the maximum term", a
  multiplier the extractor misses); to fix with the batch of corrections from Mandar's
  review. Current SUSPECT: test T2 6, T2 para 9, T4 2, T5 A 4; dev T2 4, T3 3, T4 4.
- Review sheet rebuilt: $PC_DATA/items/handcheck/handcheck_review.md, 119 test items =
  21 SUSPECT + 98 GOOD (20% per type).

## M1 step 17: hand-check result and drops (2026-11-08, Mandar)

- Mandar reviewed handcheck_review.md (119 test items: 21 judge SUSPECT + 98 judge GOOD,
  20% per type). First pass marked all 119 GOOD; Claude pointed to ~12 SUSPECT items
  whose reason the statute text supports (lookback read as a deadline, a priority rule
  read as a deadline, a conditional 20-year term, several fines in one section,
  out-of-corpus items the corpus covers, paraphrases that swap the offender). Mandar then
  dropped all 21 SUSPECT test items. The 11 dev SUSPECT items are dropped too (Claude,
  as agreed for dev). List: eval/drop_v0.json (32 IDs); every generator applies it.
- Error rate, test items in the review scope (T2 125, T2 para 77, T3 107, T4 91, T5 100 =
  500): 21 flagged and dropped (4.2%). The judge's GOOD sample: 0 errors in 98 (95% upper
  bound about 3%, rule of three). Judge pre-screen; Mandar decided every item.
- T1: Mandar reviewed 50 sampled states (handcheck_t1_reviewed.md), 50/50 GOOD. T1 has
  been regenerated since; the valid-set rules he checked are unchanged except S7 also
  accepts answer_with_citations (M1 step 14).
- 18 USC 506 fix: count-only "N times the maximum term of imprisonment" (extract_slots
  PRISON_TIMES). Only dev and train sections are affected; train unchanged; 1 new T3
  dev pair (not judged).
- Counts (train/dev/test): T1 0/50/200, T2 390/78/119 (+68 paraphrased test), T3
  525/75/107, T4 296/35/89, T5 520/91/96 (A 46, B 50). Test T2-T5 411 (+68).
- Checks: oracle dev/test 758/758; train unchanged (8,151/8,151); rule 3 still 0. Floor (a):
  T2 no-distractor 0.82 (109), T2 distractor 0.10 (10), T3 0.00, T4 0.11, T5 A 0.52,
  T5 B 0.98, paraphrased 0.03 (68).

## M1 step 18: freeze materials, draft (2026-11-08)

- scripts/freeze_manifest.py writes eval/test_manifest_v0.json: dev and test item IDs with
  the SHA-256 of each item, and SHA-256 of the spec, split, drop list, templates, schemas,
  scoring and agent code, and the section table. IDs and hashes only, no statute text.
  Draft hash 41c57488cd41...; it is rewritten at the freeze.
- docs/preregistration-v0.md: the template filled from this log. [MANDAR] fields: title,
  null hypotheses, H2 wording (X reported only), pass marks A, Y, τ, H4 cost assumptions,
  hyperparameter budget, seeds, multiple comparisons, run exclusions, known limits.

## Data upload for the GPU (2026-11-08, Mandar)

- scripts/fetch_data.py now also uploads items/* (item files, train, subsets, hand-check
  sheets and judge verdicts). Uploaded to the private dataset Rzoro/pocket-counsel-data,
  revision b85e3955506c, with the new slot table and the frontier and judge logs. Check:
  108 files match. data_manifest.json pins it.
- Floor (b): scripts/floor_nosearch.py, base Falcon-H1-3B and MobileLLM-R1-950M, test
  items, closed-book scoring. To run on a Thunder A100 (Mandar).

## M1 step 19: floor gate (b), small base models with no retrieval (2026-11-09)

Run by Mandar on a Thunder RTX A6000 (48 GB). Test items, 479. Logs in $PC_DATA/runs/.
- Tool-format run (floor_nosearch.py): MobileLLM-R1-950M 0% on every type, but only 19 of
  479 outputs parsed (448 still inside <think> at 1,024 tokens), so it shows the format
  is out of reach and says nothing about memory. Falcon-H1-3B crashed: out of memory at
  batch 16 on the naive Mamba path; not rerun in this format.
- Plain-answer run (floor_plain.py, value only or "unknown"; Mandar chose this): MobileLLM
  128 tokens, batch 32, closed think block; Falcon 32 tokens, batch 1 (padded batches
  crash in Falcon-H1's attention mask). Pass rate:
  | | T2 | T2 para | T3 | T4 | T5 A | T5 B |
  | Falcon-H1-3B | 0.00 | 0.00 | 0.09 | 0.36 | 0.85 | 0.96 |
  | MobileLLM-R1-950M | 0.08 | 0.04 | 0.13 | 0.10 | 0.41 | 0.48 |
  Scored after a parser fix: a bare "**Answer:**" line now moves to the next line; saved
  raw outputs were rescored, so these differ from the tables the instance printed.
- Reading: low on T2 to T4 (guess baseline 0.26 to 0.47; frontier closed-book 0.77 to 0.91),
  so answerable items are not guessable for these models. T5 is high because Falcon says
  "unknown" to nearly everything (0.99 on T2): T5 alone can be passed by always abstaining
  and must be read with over-abstention.
- Limits: different token limits per model; base models only.

## M1 step 20: last gate top-ups (2026-11-09)

- Mutation gate: 18 -> 28 mutations (spec asks 20). Added 8 on the near-miss rule (nonzero
  minimum, unread, wrong section, not cited, unsupported extra claim, zero twice, no
  minimum claim, never ended), a wrong amount in the interchangeable dollar slot, and a
  wrong last duplicate claim. All rejected; correct runs still pass.
- T3 rerun on today's 107 test items (the earlier ceiling run covered 24; pairs were
  re-drawn in M1 step 16), gpt-6.1-sol, same prompts: ceiling 0.95 ($0.28), closed-book
  0.90 ($0.38; earlier pair set 0.77). So the frontier's closed-book range on T2 to T4 is
  0.83 to 0.91, and T3 is more memorized than first measured. T2, T4, and T5 ceiling and
  closed-book numbers were measured before the 21 test drops; dropped items are not
  rerun, and no new items were added to those types except 1 T5 swap. Those runs also
  predate the per-item seeding (M1 step 16), so many T2 and T5 questions then had another
  template wording of the same fact; the numbers were not remeasured on today's wording.
- Correction: the OpenAI total logged in M1 step 15 ($9.15) was wrong. Runs summed to
  $7.54; with this rerun, $8.20. Anthropic $28.24.

## M1 step 21: pre-registration fields, ceiling rerun (2026-11-08, Mandar)

- Pre-registration fields set by Mandar: title; H1, H2, H3 null and rule; H4 costs; A 70%;
  Y 10%; tau 0.90 on a paired ratio; LoRA budget; seeds 0, 1, 2; H2 tests two models with
  97.5% bounds; exclusions; known limits. Document rewritten in ASD-STE100 style.
- Why A is 70%, not 80%: with about 89 items, the T4 ceiling (0.87 to 0.90) has a lower
  bound near 0.80, so 80% could fail the frontier model with the gold sections.
- Why tau is on a paired ratio at 0.90: with about 100 items the interval is near +/-8
  points. An unpaired lower bound would almost never reach 0.95 of the largest model.
- Why Y is a fixed 10%: the freeze must not depend on a rate not yet measured.
- Provisional settings kept: step limit 8, page 4,000, snippet 300, context 16,384, output 1,024.
- Ceiling rerun on today's test items, gpt-6.1-sol, $1.12: T2 1.00 (119), T2 para 1.00
  (68), T4 0.90 (89), T5 A 0.96 (46), T5 B 1.00 (50). All 187 T2 values match gold on a
  direct comparison. All 13 T2 failures in ceiling run 3 are items since dropped.
- Closed-book rerun stopped at 264 of 372: OpenAI credit ran out ($0.74). Done so far:
  T2 0.87 (119), T2 para 0.85 (68), T4 0.90 (77 of 89). Remaining: 12 T4, 96 T5.
  The 83% to 91% range in the pre-registration stays until this finishes.
- OpenAI total now $10.06.
- Open, for the first M2 GPU session: floor (b) T5 scores measure refusal. Falcon-H1 3B says
  "unknown" on 99% of answerable T2 items and 96% of T5 B items. Run a version with no
  "unknown" option, and read T5 with the refusal rate on answerable items.
- Closed-book rerun finished after credit was added (all 372 items, $1.09 in total): T2 0.87,
  T2 para 0.85, T4 0.91, T5 A abstains 0.80, T5 B abstains 0.10. With T3 0.90, the range on
  T2 to T4 is 0.85 to 0.91. OpenAI total now $10.41. This supersedes the partial numbers
  and the $10.06 total above.

## M1 freeze (2026-11-09T06:06:16Z)

- Pre-registration frozen by Mandar. Tag prereg-v0. Before the freeze: 405 tests pass, and
  all 1,008 dev and test items match the draft manifest (0 differences).
- The Thunder GPU price was not checked again at the freeze; $1.09 per hour is the logged value.
- Any later change goes in docs/deviations.md.

## M2 status (2026-11-09)

- Done: T20 (8,151 train and 279 dev examples, $PC_DATA/finetune; data revision da92f6135de7).
  Written: scripts/train_lora.py, scripts/eval_lora.py. The real T21 gate (loss falls on a
  100-example run) needs the GPU; so far only a tiny random-weight model on CPU.
- Open, before the sweep: T14 (one published number per family; an M1 exit test, not done
  at the freeze); a T1 runner (H3 needs the T1 knee); Falcon fast-path check; floor (b)
  knowledge rerun with no "unknown" option.
- Proposed T22 sizes: MobileLLM-R1 140M and Falcon-H1 1.5B.

## M2 session plan (2026-11-09)

- T22 sizes: MobileLLM-R1 140M and Falcon-H1 1.5B Instruct (smallest, and a mid size of
  the other family).
- Learning rate (pre-registration, section 5): the rate with the lowest dev loss over the
  epochs, on the 2,000 subset, seed 0. Dev loss uses $PC_DATA/finetune/dev_v0.jsonl.
- Mamba kernels for the fast-path check: prebuilt wheels mamba-ssm 2.3.2.post1 and
  causal-conv1d 1.6.2.post1 (cu12, torch 2.8, cp311), einops 0.8.1. The first pins
  (2.2.6.post3, 1.5.3.post1) have no torch 2.8 wheels and the instance has no CUDA compiler. If the 20 dev pilot items do not match, the kernels are removed and the naive
  path is used (decisions.md, M1 step 18, item 4).
- Runner: scripts/m2_session.sh (stages gate, fastpath, lr, eval, push).
- Gate run 1: Falcon-H1 1.5B ran out of memory on the naive Mamba path (one 96 GiB tensor,
  batch 8, examples up to about 5,000 tokens). Fix: fastpath stage first; if the kernels are
  rejected, MICRO=1 runs gradient accumulation weighted by label tokens, so each update equals
  one batch of 8 (the pre-registered batch size does not change).
- The fast-path check runs with the Falcon gate adapter: the base model rarely stops before
  1,024 tokens, so its naive half would take hours. Eval uses tuned models anyway. The
  kernels are installed before the gate, so training uses the fast path too.
- Adapters are stored in a private HF model repo, Rzoro/pocket-counsel-adapters
  (scripts/adapters_hub.py push / fetch), with each run's train log. Never in git. Record
  each pushed revision here.
- Fast-path check (2026-11-09, Falcon-H1 1.5B with the gate adapter, 20 dev pilot items):
  18 of 20 parsed-call lists match (t2-025eb497f222, t4-0b5f9708ab9e differ). Rejected under
  the M1 step 18 rule. Generation speed: fast 14.6, naive 11.4 tokens/s, so the naive path
  costs little at eval.
- Decided (Mandar, 2026-11-09, option A): training uses the kernels; every scored run uses the naive
  path (eval_lora.py forces it). Reason: the rule protects scored outputs; without kernels,
  Falcon training at batch 8 needs a 96 GiB tensor and has no measured speed.

## M2 session result, T22 dev slice (2026-11-10)

- Adapters: Rzoro/pocket-counsel-adapters revision f839acb109e24d8c97d5b72e68c367ce3e511e23
  (gate and lr runs, with train logs). Logs: HF dataset revision 35240c9 (runs/m2/).
- Learning rate, lowest dev loss (2,000 subset, seed 0, batch 8, MICRO 2):
  - MobileLLM-R1 140M: 1e-4 0.0759 (epoch 2), 2e-4 0.0755 (epoch 1), 5e-4 0.0906.
    Chosen 2e-4. About 166 s per epoch.
  - Falcon-H1 1.5B: 1e-4 0.0130 (epoch 1), 2e-4 0.0162, 5e-4 0.0183. Chosen 1e-4.
    About 820 s per epoch. Every run stopped after 2 or 3 epochs (patience 1).
- Dev scores (279 items, success_recovered = success_strict for both):

  | Group | MobileLLM-R1 140M | Falcon-H1 1.5B |
  |---|---|---|
  | T2 (78) | 0.71 | 0.85 |
  | T3 (75) | 0.57 | 0.88 |
  | T4 (35) | 0.03 | 0.14 |
  | T5 A (29) | 0.00 | 1.00 |
  | T5 B (62) | 0.00 | 1.00 |
  | Step-limit runs | 14 | 0 |

- MobileLLM never abstains (0 of 279), though 559 of the 2,000 train examples end in
  abstain. Falcon abstains on 3 of 153 T2 and T3 items (wrong) and 13 of 35 T4 items.
- Eval stage: 73 min, 1.22 GPU-hours for both models. The score_run.py cost column uses
  API token prices and does not apply to local models.
- T4 finding: every train T4 item (296 in the pool; 73, 145, 290 in the subsets) has the
  slot max_prison_years. Dev T4 is 30 applies, 4 deadline, 1 max_prison_years; test T4 is
  64 applies of 89. No train item of any type has the applies slot. So T4 dev and test
  ask for a claim type the models never see in training. The cause is the M1 step 7
  amendment ("train stays generated"). Larger subsets do not change this. Open: decision.

## T4 applies items for train (2026-11-10)

- Decided by Mandar: option B (programmatic train items with the applies slot). Logged
  in docs/deviations.md.
- Sources: (1) every case of conditions.py in train sections gives a yes item (the case's
  own prison value) and a no item (another prison value of the same section); (2)
  "this section shall/does not apply to X." with X a short clean noun phrase that ends
  the sentence gives a no item. Two wordings per source, all train-only.
- Yield: 142 base items from 43 sections (71 yes, 71 no; 3 scope), 284 with both
  wordings. Scope gives only 3, because most exclusion sentences go on with "unless" or
  "if" and are skipped.
- Train v1: 8,435 items; all 8,151 v0 items are byte-identical. Subsets v1: T4 is 138 /
  275 / 550 (was 73 / 145 / 290); applies is 43 / 85 / 254 of these.
- Oracle (train-only search): 284/284; 26 trajectories read page 2 or 3. Fine-tune file
  $PC_DATA/finetune/train_v1.jsonl (8,435; v0 examples identical).
- Review sample: $PC_DATA/items/t4_applies_sample_10.md. Mandar, 2026-11-10: 10 of 10 golds correct.
- Next: rerun the T22 slice (2 sizes, lr sweep, dev eval) on train v1 before T23.
- Rebuild finetune/train_v1.jsonl: cat runs/oracle-train_v0-20261109T063549.steps.jsonl
  runs/oracle-train_v1_applies-20261110T043951.steps.jsonl > STEPS, then build_finetune.py
  STEPS items/train_v1.jsonl eval/split_v0.json sections/sections_v0.jsonl OUT.
- Data: HF dataset revision ea43ca7d192d151c98a61966d3b0b28cd0babdfc (three commits; one push timed out with 408).

## M2 session 2, train v1 (2026-11-11)

- Adapters: Rzoro/pocket-counsel-adapters revision 806e19bbc789658de77a271e7e5334976b459e93
  (folder v1/). Logs: HF dataset revision 2fd40c451e763f4ddc140b8ee550ead9a1f684d3 (runs/m2-v1/).
- Learning rate (2,000, seed 0, lowest dev loss): MobileLLM 140M 2e-4 (0.0451; 1e-4
  0.0462, 5e-4 0.0453). Falcon 1.5B 2e-4 (0.0094; 1e-4 0.0098, 5e-4 0.0097). Falcon
  changed from 1e-4 on v0; the three rates are within 0.0004.
- Epoch times: 140M 2,000 about 167 s, 8,000 about 610 s; Falcon 1.5B 2,000 about 800 s,
  8,000 about 2,940 s. Peak memory at MICRO 2: 22 GB and 53 GB.
- Dev scores: see docs/m2-go-no-go.md, section 1. 1,674 runs: 0 infra_failed,
  0 context_exceeded, 20 step-limit runs.
- Single-seed noise: MobileLLM 140M at 2,000 went from T5 B 0.00 (v0) to 1.00 (v1) with
  the same learning rate; the subsets differ by 65 items. The M2 v0 reading "140M does
  not learn to abstain" is withdrawn.
- Proposed (T23 draft, docs/m2-go-no-go.md): train size 8,000 for every model; M3 as
  resumable jobs. Mandar, 2026-11-11: 60 to 70 GPU-hours is acceptable; concern that
  an instance can stop after about 12 hours.
- T23 decided (Mandar, 2026-11-11): GO to M3, train size 8,000 for every model, GPU A100
  80GB for every M3 run. Every M3 score goes to git too (results/m3/, pushed by the
  runner after each job), not only to HF.

## M3 runner (2026-11-11)

- scripts/m3_runner.py runs results/m3/plan.json: one job per (model, seed), 18 jobs.
  Job: train on the 8,000 subset (train v1) at the model's lr, score the best adapter on
  the frozen test set (479 T2 to T5 items, each checked against its manifest hash), sync.
- Resume (Mandar: Thunder sessions can die): train_lora.py --resume saves the adapter,
  optimizer, dev losses, and random state after each epoch and continues after the last
  finished epoch (a CPU test shows a resumed run equals an uninterrupted one, weight for
  weight). eval_lora.py --run-id --resume skips finished items and drops the steps of a
  cut item. A job is done when its row is in results/m3/runs.jsonl.
- Sync after each job: adapters and logs to HF; the row, results/m3/table.md, and
  data_manifest.json committed and pushed to git (Mandar, 2026-11-11). A failed sync does
  not stop the sweep.
- GPU-hours per job are measured by the runner (train and eval, summed over restarts).
- Plan: lr 2e-4 for MobileLLM 140M and Falcon 1.5B (M2 v1); the other four are filled from
  session A (see M3 learning rates). micro 2, and 1 for Falcon 3B.

## M3 learning rates, session A (2026-11-11)

- Rule (pre-registered): lowest dev loss on the 2,000 subset, seed 0, over {1e-4, 2e-4,
  5e-4}. Best dev loss of each run (epoch in brackets); every run stopped by patience 1:

  | Model | 1e-4 | 2e-4 | 5e-4 | Chosen |
  |---|---|---|---|---|
  | MobileLLM-R1 360M | 0.0330 (2) | 0.0332 (3) | 0.0301 (2) | 5e-4 |
  | MobileLLM-R1 950M | 0.0156 (3) | 0.0163 (1) | 0.0203 (3) | 1e-4 |
  | Falcon-H1 0.5B | 0.0144 (1) | 0.0127 (1) | 0.0160 (2) | 2e-4 |
  | Falcon-H1 3B | 0.00836 (2) | 0.00838 (2) | 0.0097 (3) | 1e-4 |

- Falcon 3B: 1e-4 and 2e-4 differ by 0.00002; the rule picks 1e-4. The rates are close
  for every model, so the choice is unlikely to drive the size curve.
- 950M at 5e-4 jumped to 0.083 at epoch 4 (unstable); not chosen.
- Peak memory on the 2,000 subset: 360M 28 GB, 950M 44 GB, Falcon 0.5B 38 GB (micro 2);
  Falcon 3B 43 GB (micro 1). Seconds per epoch on 2,000: 255, 521, 590, 1,077.
- results/m3/plan.json now has all six rates. Session A: 3.1 GPU-hours (lr stage).

## T1 runner (2026-11-11)

- scripts/eval_t1.py: for each T1 state, the logged calls and results are replayed into
  the policy history in the training format (each call as its JSON text, each result
  through observe()); the model makes one greedy call; check_route scores it (well-formed
  and in the valid next calls). No tool runs. Same rules as eval_lora: naive Falcon path,
  3 OOM retries then infra_failed, context_exceeded counts as failed, --resume by item.
- Groups for H3 (the state kind S0 to S7 is not stored in the items): start, search or
  read, answer now, abstain allowed, near miss read, from the set of valid next calls.
- M3 jobs run it on the 200 test states after the T2 to T5 eval (hashes checked against
  the manifest); the row and table get a T1 column. A stub policy on all 250 real T1
  states gives the expected pass or fail for every state.

## T14 method (2026-11-11, approved by Mandar)

- T14 (Execution Plan): reproduce one published benchmark number for the smallest model in
  each family; done when the number matches within stated noise.
- Benchmark: GSM8K test (1,319), the one benchmark both pinned model cards report.
  - MobileLLM-R1-140M: card 4.1 (0-shot pass@1). Card setup: system prompt "Please reason
    step by step, and put your final answer within \boxed{}.", chat template. Not stated:
    decoding and length; we use greedy and 4,096 new tokens. Score: last \boxed{} number.
  - Falcon-H1-0.5B-Instruct: card 68.39. Report (arXiv 2507.22448, Table 19): lm-eval-harness,
    5-shot, strict match, default settings. We use lm_eval 0.4.9 defaults, batch 1 (padded
    batches crash Falcon-H1).
- Noise: neither card states it. Pass if the published number is inside the run's 95%
  interval (Wilson for MobileLLM; lm-eval's standard error for Falcon).
- Runs in a separate venv (.venv-t14) so the main venv does not change; results to
  results/t14/summary.json (git) and logs to HF.
- Mandar approved the method (2026-11-11). Run after the M3 sweep, not beside it, so M3's
  GPU-hours (H4) are measured on an unshared GPU.

## Floor (b) rerun with no "unknown" option (2026-11-11)

- Why: in the first plain-answer run, Falcon-H1-3B said "unknown" to 99% of T2, so its
  T2 to T4 floor measured refusal, not knowledge (open item, 2026-11-09).
- scripts/floor_plain.py --no-unknown: the system prompt drops "If you do not know, reply:
  unknown" and says "If you are not sure, give your best guess." Test T2 to T4 only (383
  items; T5 needs abstention, so it is skipped). Scoring is unchanged; the table still
  shows the share of replies that refuse.
- Same models and settings as the first run: Falcon-H1-3B-Instruct (32 tokens, batch 1) and
  MobileLLM-R1-950M (128 tokens, batch 32, closed think block). Falcon now uses the naive
  path explicitly (the instance has the kernels; the first run had none).
- scripts/floor_b_session.sh runs both after the M3 sweep (not beside it, as for T14);
  logs to HF, table to results/floor_b/no_unknown.txt in git.

## T2 para in M3 is limited by retrieval (2026-11-11, found during M3)

- First M3 job (MobileLLM-R1-140M, seed 0, test): T2 0.77 but T2 para 0.01 (68 items).
- Cause, from the step logs: the model searches once with the question word for word, then
  reads or abstains; it never searches again. The search finds the gold section in the top 5
  for 113 of 119 T2 items but only 19 of 68 T2 para items, since paraphrases avoid the
  statute's words. On a miss the model abstains "not_in_corpus", as in training; even with
  a hit it abstained on 15 of 19.
- The recipe explains it: oracle paths for single-hop items are "search the question, read,
  answer", and T5 A paths teach "nothing relevant in the hits, abstain". No training path
  shows a second, reworded search.
- Not a bug, and nothing changes: the recipe is frozen and T2 para is a pre-registered group.
  Read T2 para as bounded by retrieval in this recipe; if it stays near zero at every size,
  it is a limitation (no query rewriting in programmatic SFT data), not a size result.
  Matters for H2: a frontier model searches again.

## M4 analysis script (2026-11-13, approved by Mandar)

- scripts/m4_analysis.py: the pre-registered analysis of the 18 M3 jobs; writes
  results/m4/summary.json and results/m4/report.md (2,000 bootstrap draws, seed 0).
- Details the pre-registration does not fix, set here (after the M3 means were seen):
  1. Score: T2 is the 119 original-wording items; T2 para (68) is reported, not in the
     score (prereg section 3 calls it a separate subset). T5 is A and B together.
  2. Bootstrap: one draw of split units per round, shared by all models (paired); a T5 A
     item has no unit and is its own cluster; each model's seeds drawn with replacement.
  3. "97.5% bound" (H2) = bound of the two-sided 97.5% interval (1.25th / 98.75th
     percentile); "95% bound" (knee) = 2.5th percentile.
  4. Unsupported-claim rate: unsupported / claims in final answers, pooled over items;
     slots skipped as in scoring.py; on T5 B, "minimum 0" is not counted (no text form,
     as in near_miss_answer). No claims on a type = rate 0 (prereg).
  5. H1 curves, both 2 parameters in x = ln(params): log-linear y = a + b x; saturating
     y = 1 - exp(a + b x) (ceiling 1). Leave-one-size-out squared error on seed means.
  6. A knee at the largest size means no smaller size is within tau.
  7. H4 local: eval GPU-hours x $1.09 / utilization / solved test items (all 479).

## Extension: more families (2026-11-13)

- Mandar: extend to more families, up to about 7B; one family per lab (Gemma 3 instead of
  Qwen3, to avoid two Qwen families); exploratory H2 for new models of 3B or less.
- Draft pre-registration: docs/preregistration-ext-v1.md; plan: results/m3/plan_ext.json
  (lr null until the extension lr sweep). Models and checks: docs/models.md, Extension.
- Code: adapters.tool_message_mode "user" and tool_message; adapters.lora_targets;
  train_lora --grad-ckpt; m3_runner passes grad_ckpt; m2_session.sh GRAD_CKPT. The 6
  registered models keep their tool modes (MobileLLM dict, Falcon str; checked before and
  after the change) and LoRA targets.

## T14 result: both published numbers reproduced (2026-11-13)

- Method as approved (T14 method, 2026-11-11). Results: results/t14/summary.json; logs on HF.
- MobileLLM-R1-140M, GSM8K 0-shot: 62 / 1,319 = 4.7, Wilson 95% [3.68, 5.98]; card 4.1.
  PASS.
- Falcon-H1-0.5B-Instruct, GSM8K 5-shot strict match, lm-eval 0.4.9 defaults, batch 1,
  naive Mamba path: 66.19, 95% [63.63, 68.74]; card 68.39. PASS.
- The gate "reproduce one published number" is met for both families.

## Floor (b) no-unknown result (2026-11-13)

- Results: results/floor_b/no_unknown.txt (T2 to T4, 383 test items; no replies refuse).

  | Model | T2 | T2 para | T3 | T4 |
  |---|---|---|---|---|
  | Falcon-H1-3B, base, no unknown | 0.12 | 0.10 | 0.14 | 0.48 |
  | Falcon-H1-3B, first run (unknown allowed) | 0.00 | - | 0.09 | 0.36 |
  | Falcon-H1-3B, M3 agent (seed mean) | 0.94 | 0.05 | 0.97 | 0.61 |
  | MobileLLM-R1-950M, base, no unknown | 0.11 | 0.06 | 0.13 | 0.24 |
  | MobileLLM-R1-950M, first run | 0.08 | - | 0.13 | 0.10 |
  | MobileLLM-R1-950M, M3 agent (seed mean) | 0.85 | 0.00 | 0.99 | 0.30 |

- Read: on T2 and T3 the closed-book floor is low (0.11 to 0.14), so the agents' T2 and T3
  scores come from retrieval, not memory.
- T4: the closed-book floor is close to the agent score (Falcon 3B 0.48 vs 0.61; MobileLLM
  950M 0.24 vs 0.30). Many T4 answers are yes / no or a small set of prison terms, so a
  guess often passes. T4 gains over the floor are small; report T4 next to its floor.
- T2 para: the closed-book floor (0.10, 0.06) is at or above the agents (0.05, 0.00). This
  agrees with "T2 para in M3 is limited by retrieval".
- Not a pre-registration change: floor (b) is reported beside the models, as registered;
  this run replaces the refusal-dominated T2 to T4 floor in the report, with both shown.

## Extension gate and memory settings (2026-11-13)

- Gate (scripts/m2_session.sh gate, 100 examples, lr 2e-4, micro 1, seed 0): all 11 new
  models PASS (loss falls). 0.38 GPU-hours. Peak GB at micro 1: SmolLM2 135M 3.3, 360M 5.3,
  1.7B 11.4; Gemma 3 270M 7.7, 1B 13.0, 4B 27.2; Qwen2.5 0.5B 9.5, 1.5B 16.4, 3B 25.2,
  7B 39.0; Falcon-H1 7B 47.4. Adapters: Rzoro/pocket-counsel-adapters 141d437.
- The gate's 100 examples are at most 8.0k characters; the 2,000 and 8,000 subsets both
  reach 18.9k (same longest example). Measured in session A, the full peak / gate peak was
  1.83 (Falcon 3B, micro 1) and 2.0 to 2.2 (360M, 950M, Falcon 0.5B, micro 2).
- Projected full peak, and setting (80 GB GPU):
  - micro 2 for the 8 models of 3B or less (highest: Qwen2.5 3B, about 55 GB).
  - micro 1 for Gemma 3 4B (about 50 GB) and Qwen2.5 7B (about 71 GB).
  - Falcon-H1 7B: about 87 GB at micro 1, over 80 GB, so micro 1 with --grad-ckpt
    (pre-registered fallback; same gradients).
  - Qwen2.5 7B runs without --grad-ckpt first. If its lr runs run out of memory, it is
    rerun with --grad-ckpt and logged here. The lr runs use the 2,000 subset, whose longest
    example equals the 8,000 subset's, so they test the sweep's memory.
- Gemma 3 warns "train with eager attention instead of sdpa". The warning comes from Gemma 2,
  whose attention soft-capping sdpa cannot do; Gemma 3 has no soft-capping
  (attn_logit_softcapping None), so sdpa computes the same attention. Not changed.

## Extension learning rates, part 1 (2026-11-14)

- Rule (pre-registered): lowest dev loss on the 2,000 subset, seed 0, over {1e-4, 2e-4,
  5e-4}. Best dev loss (epoch) and peak GB; every run stopped by patience 1. Logs:
  Rzoro/pocket-counsel-adapters v1/lr-*.

  | Model | micro | Peak GB | 1e-4 | 2e-4 | 5e-4 | Chosen |
  |---|---|---|---|---|---|---|
  | SmolLM2 135M | 2 | 18 | 0.03138 (2) | 0.02826 (3) | 0.02726 (2) | 5e-4 |
  | Gemma 3 270M | 2 | 36 | 0.02635 (2) | 0.02857 (2) | 0.03177 (1) | 1e-4 |
  | SmolLM2 360M | 2 | 26 | 0.02541 (2) | 0.02256 (3) | 0.02098 (1) | 5e-4 |
  | Qwen2.5 0.5B | 2 | 39 | 0.01797 (1) | 0.01701 (1) | 0.01960 (1) | 2e-4 |
  | Gemma 3 1B | 2 | 56 | 0.01992 (2) | 0.02397 (1) | 0.02653 (1) | 1e-4 |
  | Qwen2.5 1.5B | 2 | 62 | 0.01333 (2) | 0.01738 (1) | 0.01905 (1) | 1e-4 |
  | SmolLM2 1.7B | 2 | 44 | 0.01377 (2) | 0.01500 (1) | 0.01376 (1) | 5e-4 |
  | Gemma 3 4B | 1 | 54 | 0.01607 (1) | 0.01479 (2) | 0.01746 (2) | 2e-4 |
  | Qwen2.5 7B | 1 | 65 | 0.01304 (2) | 0.01080 (2) | 0.01441 (3) | 2e-4 |

- SmolLM2 1.7B: 5e-4 and 1e-4 differ by 0.00001; the rule picks 5e-4 (as for Falcon 3B in
  session A, a near tie is decided by the rule).
- Qwen2.5 7B fit at micro 1 without --grad-ckpt (65 GB), so it keeps none.
- Memory projection was wrong for large vocabularies. Projected from the gate (x2.2):
  Gemma 3 1B 29 GB, Qwen2.5 1.5B 36 GB; measured 56 and 62 GB. Gemma 3 (262k tokens) and
  Qwen2.5 (152k) have larger vocabularies than MobileLLM and Falcon-H1, and the logits grow
  with sequence length x vocabulary x micro, so the longer subset examples cost more.
- Qwen2.5 3B, 1e-4, micro 2 stopped in epoch 1 with no epoch logged and no adapter (out of
  memory, confirmed: CUDA out of memory, 73.3 GiB allocated, 4.82 GiB more requested on a
  79.3 GiB GPU). Under the pre-registered order (micro 1
  if micro 2 does not fit), it reruns all three rates at micro 1 after Falcon-H1 7B. micro
  changes memory, not the update (batch 8). plan_ext.json: Qwen2.5 3B micro 1.
- Falcon-H1 7B (micro 1, --grad-ckpt) and Qwen2.5 3B: part 2.

## Extension learning rates, part 2: Falcon-H1 7B (2026-11-14)

- micro 1, --grad-ckpt. Best dev loss (epoch): 1e-4 0.00953 (1), 2e-4 0.00958 (2), 5e-4
  0.01120 (2). Chosen 1e-4 (near tie with 2e-4, 0.00005; the rule decides). Peak 24.6 GB;
  about 2,600 s per epoch on the 2,000 subset. 6.0 GPU-hours for the three runs.
- Peak with --grad-ckpt is far below 80 GB, but there is no measurement without it, so the
  sweep keeps --grad-ckpt (same gradients; it costs training time only, and H4 uses eval
  GPU-hours).

## Extension learning rates, part 3: Qwen2.5 3B; plan complete (2026-11-14)

- micro 1 (micro 2 ran out of memory). Best dev loss (epoch): 1e-4 0.01280 (2), 2e-4
  0.01415 (3), 5e-4 diverged (0.01861 at epoch 1, 3.229 at epoch 2; stopped by patience 1).
  Chosen 1e-4. Peak 45.8 GB; about 795 s per epoch on the 2,000 subset.
- results/m3/plan_ext.json now has all 11 rates. Sweep: 33 jobs (11 models x seeds 0, 1,
  2), none done before; the 18 registered jobs are not rerun (runs.jsonl).
- Extension lr stage: 19.8 GPU-hours of training (sum of epoch seconds in the train logs;
  model loading not counted), plus the gate, 0.38 GPU-hours.

## Transfer addendum: Title 42 (2026-11-17)

- Mandar: add an evaluation on an unseen US Code title; arXiv target moves from Dec 1 to
  Dec 8 for it. Evaluation only: no training data, no new adapters.
- Title 26 first chosen, then rejected: by recomputing T5 A item IDs, 34 training T5 A
  items (abstain) come from 22 Title 26 sections, mostly chapter 51 penalties, where most
  generated Title 26 items fall. Title 42: 22 dev T5 A items (20 sections), no training
  item. Title 16: too few items (dry run T3 10, T5 B 4).
- Dry run on Title 42 (not saved as items): T2 140, T3 19 within chapters or 36 across
  chapters (cap 3), T4 generator 3, T5 B 19, after dropping the 20 dev T5 A sections.
- The system prompt names the corpus titles, so these runs say "Titles 15, 18, 29 and 42";
  a seed 0 control run on the main test measures that change.
- Judge pre-screen (claude-fable-5-1) and the gpt-6.1-sol ceiling approved by Mandar.
- Frozen: docs/preregistration-t42-v1.md, tag prereg-t42-v1.

## Title 42 items built, checked, and frozen (2026-11-17)

- Build (scripts/gen_t42.py, frozen generators, seed 20261106): T2 140, T3 36
  (cross-chapter, cap 3), T4 43 (3 generated + 40 drafted by claude-opus-5-5 from 20 rules
  in 20 chapters, each with an applies-yes and an applies-no item, passed
  check_t4_hand.py), T5 B 19. T5 A: 45 of the 46 main-test items kept; 1 dropped by the
  four-title heading re-check (t5a-9a5fbf044825). Draft 283 items.
- Search index over four titles: bge-base-t42, 11,145 docs, 39,964 chunks.
- Gates on the draft: oracle 283/283; leakage rule 3 = 0; 13-gram report read (max
  item-section share 0.27, no gold window in train); floor (a) T2 easy 0.86, T2 hard
  0.18, T3 0.00, T4 0.02, T5 A 0.53, T5 B 0.95 (main test: 0.82, 0.10, 0.00, 0.11, 0.52,
  0.98). Distractors: 120 of 140 T2 items have one, 17 ranked above gold.
- Judge pre-screen (claude-fable-5-1, 238 items, $9.38): SUSPECT T2 19, T3 6, T4 0, T5 B 0
  (10.5%; main study 4.2%). Causes: look-back periods ("the 3 years before applying")
  read as deadlines; a fine or prison term that belongs to a narrow sub-offense of a long
  section asked by the section heading; several same-slot values in one section; one
  unit mismatch (business days). The 6 T3 items all use 1437d, 9604, or 262.
- Mandar's check (review_t42.md: 25 SUSPECT + 10 random GOOD): all 25 SUSPECT dropped
  (list in $PC_DATA/t42/items/dropped_handcheck.json); 10 of 10 GOOD sample confirmed,
  error rate on the sample 0/10.
- Final: 258 items (T2 121, T3 30, T4 43, T5 A 45, T5 B 19). T3 is at the registered
  minimum of 30, so the Title 42 score uses all four types. Oracle on the final set
  258/258 (search bypass 6).
- Frozen: eval/test_manifest_t42_v1.json (freeze_manifest.py --set t42), manifest_sha256
  eceb2e0cca250ee49a4f7baa23afbd67a7e69b34cc4d623c85aa8a6033e34b05. Items file
  $PC_DATA/t42/items/test_t42_v1.jsonl, sha256
  4d67df9aa1af063969e872c4f8c63a31097ad788300b06a0d4ca74fa60b4a12e.
- M3 sweep note: GPU time lost to the instance maintenance (Qwen2.5-7B s2 eval from item
  207 and epoch 4) and to the manual stop mid-epoch 4 is not counted in the per-job
  GPU-hours; those jobs resume from the last saved epoch checkpoint.

## M4: the reported-only metrics added (2026-11-18)

- preregistration-v0 section 6 lists metrics beside success_recovered that m4_analysis.py did
  not compute. Added from the step logs (no new runs): answer correct and evidence recall
  (pooled and per type T2 to T4, the continuous measures), evidence precision, wrong-citation
  rate, invalid-call rate, over-abstention, false-answer rate, mean steps, mean tokens,
  search bypass. Definitions in the m4_analysis.py docstring. Reported only; no verdict uses
  them. H1 to H4 results unchanged (re-run checked value by value).
- m4_analysis.py now reads only the 6 registered models from runs.jsonl; the extension
  analysis (E1 to E4) is a separate script, not written yet.
- Paper table: paper/tables/other_metrics.tex (scripts/paper_tables.py).

## Title 42 runs: floor (b) done; control crash fixed (2026-11-19)

- Floor (b) on the 258 Title 42 items (results/t42/floor_b/): T2 and T3 at most 0.10 for
  both base models; Falcon-H1-3B T4 0.53 (unknown allowed) and 0.60 (best guess), above the
  main-test 0.36 and 0.48, so Title 42 T4 is read next to its floor.
- The first control job crashed on its first item: eval_lora.py put "corpus": "t42" in the
  run fields, which go into every step record, and the frozen step_log schema has no such
  field. Fix: the corpus is no longer a run field (eval_lora.run_fields); the run ID
  (control-* or t42-*) and the results/t42 row ("corpus": "t42") name it, and the eval log
  prints it. Logging only: prompt, corpus, index, and scoring are unchanged, so not a
  deviation. About 12 GPU-hours idle between the crash and the restart.

## Extension analysis run; Title 42 T3 plateau explained (2026-11-21)

- results/ext/ (scripts/ext_analysis.py, all 17 models, 51 jobs): E1 supported (saturating
  better in 5 of 5 families and in the shared fit); E3 not supported (T1 first in 1 of 5);
  E4: no new model of 3B or less is reliable (T4 mark A fails for all 8). Registered-6
  numbers match results/m4 exactly.
- Title 42 runs finished (51 jobs + 17 control + floors); logs on HF, rows in results/t42.
- Exploratory look at the Title 42 T3 plateau (0.54 for 7 models): 10 of 30 T3 items are
  never solved by any of the 24 runs of 1.5B and larger models. The gold values are right
  (checked in the section text). Cause: read_section returns 4,000-character pages, and the
  penalty clause in those sections is past page 1; 98.7% of 38,148 read_section calls in all
  runs ask for page 1 only (training: 264 of 8,435 examples read page 2 or later).
  Items needing a section longer than one page: Title 42 T2 42%, T3 63%, T4 9%; main test
  T2 9%, T3 6%, T4 43%. Larger models on Title 42, by where the answer phrase is: T2 page 1
  0.90 vs later page 0.42; T3 0.85 vs 0.22.
- Reading: much of the Title 42 drop on T2 and T3 is a section-length shift (models do not
  page), not unseen-law reasoning. It may also explain part of the main-test T4 gap. To be
  reported in X5/X6 as exploratory; no item is removed (the items are valid).

## Title 42 analysis X1 to X6 run (2026-11-21)

- scripts/t42_analysis.py (tests in tests/test_t42_analysis.py), 2,000 draws; results in
  results/t42/report.md and summary.json.
- X1: no model transfers (R 0.60 to 0.81; upper bounds 0.73 to 0.90). X1c: the control ratio's
  interval excludes 1 for 5 of 17 models (Falcon-H1 1.5B up; Qwen2.5 0.5B, 1.5B, 7B and
  SmolLM2 1.7B down, by at most 0.031); X1 is read with that shift stated.
- X2: Spearman 0.978 [0.90, 0.99]; score rises with size on Title 42 in all 5 families.
- X3: knee holds in 3 of 5 (supported), but for Gemma 3 and MobileLLM-R1 it is the largest
  size on both tests; Falcon-H1 moves from 3B to 7B (against 3B: 1.5B on both); SmolLM2
  moves from 360M to 1.7B.
- X4: saturating better in 4 of 5 families and in the shared fit (supported).
- X5: T4 is the lowest type in all 5 families on both tests. X6: a gold section is found by
  some search on 95% to 98% of T2 to T4 items, so the Title 42 losses are in reading, not
  retrieval (see the post hoc paging table).
- Choices made in the script (not fixed by the addendum): X5 "T4 lowest" uses the family
  mean per type; X6 "first search returns a Title 42 section" is any hit, with the top hit
  also reported; X1c and X1 use the four-title section texts for citation support.

## Title 42 ceiling; T4 and section length (2026-11-21)

- Ceiling (registered anchor, approved 2026-11-17): gpt-6.1-sol given the gold sections,
  four-title prompt (frontier_probe.py --corpus t42, new flag; the v0 prompt is unchanged),
  258 items, $1.03 (plus at most one failed call, about $0.01, from a brotli version clash:
  openai 3.46.0 needs brotli >= 1.2; pinned in requirements.txt). Score 0.98: T2 1.00,
  T3 1.00, T4 0.93, T5 A 0.98, T5 B 1.00 (main test: T2 1.00, T3 0.95, T4 0.90, T5 A 0.96,
  T5 B 1.00). Failures: 3 T4 items answered "conditional" where gold is "yes", 1 T5 A item
  answered. Given full sections, every Title 42 T3 item is solvable: the models' T3 loss is
  the paging effect, not item quality.
- Post hoc, main test T4 by section length (38 items need a section longer than one page,
  51 do not): every model is lower on the long ones (e.g. Qwen2.5 3B 0.67 vs 0.42, Gemma 3
  4B 0.58 vs 0.18), but short-section T4 is still the lowest type (0.22 to 0.73). So length
  explains part of the T4 gap, not all of it. Page-2 reads are 0% to 3.2% for every model;
  Falcon-H1's smaller long-section drop is not from paging (its base-model T4 floor is high).
- Paper: paper_tables.py writes ext_results.tex, transfer.tex (with the ceiling row) and
  paging.tex; table environments added to sections 4 and 5 with \TODO captions.

## Ablations: addendum and code (2026-11-21)

- Mandar asked for all ablations on the skeleton list (A1 to A6, A9), on MobileLLM-R1 140M
  and Falcon-H1 1.5B, plus P1 (page size) as a logged deviation. Draft addendum:
  docs/preregistration-abl-v1.md; it freezes as tag prereg-abl-v1 when approved.
- A5 log bound, seed 0 runs: items with at least one invalid call are 0.2% (Qwen2.5 0.5B) to
  9.8% (Gemma 3 270M) of 479; MobileLLM-R1 140M 6.5%, Falcon-H1 1.5B 1.0%. Too large for the
  140M model to settle A5 from logs alone, so A5 also runs constrained decoding.
- Choices not on the skeleton list, fixed in the addendum: LoRA rank arms keep the reference
  lr and set alpha = 2 x rank; full fine-tuning gets its own lr set {1e-5, 2e-5, 5e-5} by the
  registered rule, float32 weights with bfloat16 autocast; A3 gold evidence puts the required
  gold sections first in every search; P1 uses 16,000-character pages.
- Runner: scripts/abl_runner.py (tests/test_abl_runner.py): 15 eval jobs, 15 lr runs, 27
  train jobs. Estimate about 95 to 100 GPU-hours.

## Paper framing: one 17-model study (2026-11-21)

- Mandar: the public paper reports all 17 models as one study, with no registered/extension
  split and no internal labels (E1 to E4, X1 to X6, tags) in the main text. Hypotheses H1 to
  H4 are stated in plain words in the introduction and precisely in Section 3.
- Kept (agreed): one disclosure paragraph in Section 3 (plan fixed before training for six
  models; eleven models and Title 42 added after, same rules) and Appendix A (the plan, the
  six-model verdicts, every change). H1 is supported on 17 models but not on the first six;
  the paper says so. H2 and H3 are not supported either way.
- New analysis: results/ext/summary.json gains "marks" (marks A and Y for all 17 models) and
  "seed_consistency" (T2 to T5 items passed in all, some, no seeds); old keys are unchanged.
  No model of any size meets mark A on T4; Falcon-H1 3B and Qwen2.5 3B meet every other mark.
  T4 items that flip with the seed: 28% (Falcon-H1 3B), 34% (Qwen2.5 3B).
- Tables: paper_tables.py now takes results/ext/summary.json; main_results.tex has 17 models;
  new reliability.tex; ext_results.tex removed.

## Frontier agent run, X and H4 (2026-11-21)

- Run: gpt-6.1-sol with the four tools, the registered prompt, step limit 8, 479 main-test items
  (scripts/frontier_agent.py; approved by Mandar, about $5-15). Cost $4.88, pilot $0.15. Logs on HF
  (runs/frontier/, revision 9c432ec3). Analysis: scripts/frontier_analysis.py ->
  results/frontier/summary.json, report.md; paper table frontier.tex.
- Score 0.968 [0.943, 0.986]; meets marks A and Y on every type (T4 lower 97.5% bound 0.83).
  X: Falcon-H1 3B 0.90 [0.86, 0.95], Qwen2.5 3B 0.89 [0.84, 0.93].
- H4 at the score knees (results/ext): local cheaper at 100% (5 of 5), at 50% (4 of 5; not
  Falcon-H1 3B), dearer at 10% (5 of 5). Break-even 16-31%, Falcon-H1 3B 62%.
- Correction to the paper: paraphrased T2 is not a retriever limit. The frontier agent finds the
  gold section on 0.97 of paraphrased items with the same retriever and passes 0.985. Small models
  copy the question into the first search (76-90%) and search about once; training trajectories
  never reword a question (T2/T4/T5 search the question verbatim, T3 searches headings). This
  confirms the 2026-11-11 note "T2 para in M3 is limited by retrieval": the limit is the recipe.

## Failure taxonomy rules (2026-11-22, written before any count)

Descriptive error analysis (paper section 7; categories from docs/paper-skeleton-v0.md). Each
failed main-test item (success_recovered false; 479 items with paraphrased T2) of the 51 M3 jobs
gets one cause, the first rule that applies: (1) bad format: no accepted final call and at least
one invalid step; (2) step-limit loop: no accepted final call, all steps valid; (3) false answer:
must abstain, answered; (4) over-abstain: answerable, abstained; (5) wrong section: answer cites
no required section; (6) missing hop: cites some but not all required sections; (7) wrong tool:
cites a section never opened with read_section; (8) wrong value: claims do not match gold;
(9) unsupported claim: a claim's value is in no cited section. Anything else is "other" (expected
0, a scoring gap). Reported as the seed-mean share of all items per model and per type; "first to
fall" per family = smallest size whose share is at most half that of the family's smallest model.
Code: scripts/failure_taxonomy.py. No interval; not a hypothesis test.

## Total API spend (2026-11-22)

Summed from the running totals above (each includes the earlier runs): OpenAI $16.47 = $10.41
(through the M1 step 21 closed-book rerun) + $1.03 (Title 42 ceiling; plus at most $0.01 for one
failed call) + $0.15 (frontier pilot) + $4.88 (frontier agent run). Anthropic $37.62 = $28.24
(judge runs 1 to 3, main study) + $9.38 (Title 42 judge pre-screen). Total $54.09. Not counted:
the T08 smoke test (10 items, estimated $0.09, not itemized). Paper section 11 uses these figures.

## Venue (2026-11-30, Mandar)

ACL 2027 through ACL Rolling Review, ARR deadline January 4, 2027 (AoE). Replaces the 2026-11-24
options (A: IEEE TCSS special issue, Dec 1; B: arXiv then IJCNN 2027). Reasons: the readers who
would use and cite the work (RAG, agents, small models, legal NLP) are at ACL; IJCNN is broad and
TCSS's scope (social systems) fits poorly; Dec 1 is not feasible with the ablations still running.
Format: ACL long paper, 8 pages of main text; Limitations (required) and Ethics do not count;
references and appendices unlimited. Content cut from the main text moves to the appendix, not out
of the paper. The paper moves from IEEEtran to the ACL style: one source, review mode (anonymous)
for ARR and preprint mode for arXiv. ARR allows arXiv preprints (check the policy at submission).
If ARR rejects: COLM 2027 or the next ARR cycle. ICAIL 2027 (Jan 28) is excluded while the paper
is under ARR review (no dual submission).

## Claims about cited work checked (2026-12-01)

- Every `% VERIFY` comment in the paper checked against the source (arXiv abstract pages; full
  text for LegalBench-RAG, Chinchilla, Miller 2024; Hugging Face card for bge-base-en-v1.5).
- Hold as written: Magesh 2024 (RAG legal tools hallucinate 17-33%), Belcak 2025 (position
  paper, no size sweep), ReAct, LoRA, Biderman 2024 (learns less, forgets less; code and math),
  LegalBench-RAG (NDAs, M&A, commercial contracts, privacy policies; each query answered by
  exactly one document), ALCE, Kaplan, Chinchilla (parametric L(N, D)), Wei, Schaeffer, Miller
  (clustered SEs; paired analysis), C-Pack is the paper the BGE card asks to cite; model
  references verified 2026-11-30.
- Reworded: FireAct ("small" models -> "such as Llama-2 7B"; amount and variety of data);
  LegalBench (tasks of six types from existing frameworks, not a taxonomy it defines).
- Literature search for earlier size sweeps (web search, 3 queries): none matches the claim.
  Closest, now cited as concurrent work: Szot et al. 2026 (arXiv 2610.37648; tool-use scaling
  laws, four sizes, generic tools) and Awasthi & Khaparde 2026 (arXiv 2612.01130; five prompted
  small models, single-pass legal RAG over case law). Read but not cited: Wang & Huang harness ladder
  (2611.21407; four rungs 0.75B-4.7B, no fine-tuning, not legal), Wang & Brorsson (2604.19299;
  prompted models under 10B, three agent paradigms).

## Release scope (decided 2026-12-04)
- Release: code (fresh public GitHub repo from PUBLIC_FILES, MIT), task suite and training
  trajectories (HF Rzoro/legal-rag-suite, CC BY 4.0 for items, OLRC notice), adapters (each
  under its base model's license).
- Do not release: run logs (evaluation trajectories, per-step logs). Result tables stay in
  the public repo's results/ if that folder is approved.
- Adapters: one public HF repo per base model (17), main-sweep adapters only (m3/, seeds
  s0-s2 as subfolders). Not released: ablation adapters, full fine-tunes, lr/gate/pilot
  runs, train_log.jsonl.
- Names (approved 2026-12-04):
  - Code: GitHub m-np/pocket-counsel-release (public, fresh history). The private
    m-np/pocket-counsel stays as is.
  - Data: HF dataset Rzoro/legal-rag-suite (items + train trajectories).
  - Models: Rzoro/pocket-counsel-<base model, lowercase>-lora, 17 repos, e.g.
    Rzoro/pocket-counsel-falcon-h1-1.5b-instruct-lora; seeds s0/ s1/ s2/.
  - Collection: HF collection titled "pocket-counsel-collections".
  - Gated (license acceptance before download): the three MobileLLM-R1 repos and
    Qwen2.5 3B (noncommercial licenses).
- Release build (2026-12-04, all local, nothing uploaded):
  - Code export: scripts/export_public.py (+ release_overrides/ for README and the public
    data manifest); safety scan scripts/scan_public.py: no real findings.
  - Dataset: scripts/build_dataset_release.py, 36 files, 768.8 MB, hashes equal to the
    private manifest. Not released: runs/, review sheets (*.md), judge outputs, drafts, pilot.
  - Adapters: 51 main-sweep adapters downloaded and checked against the LFS SHA-256 at each
    job's adapter_revision (0 mismatches); scripts/build_model_repos.py builds 17 repos (3.4 GB).
  - License duties met in the adapter repos: copy of the base license (LICENSE or LICENSE.md);
    NOTICE for Qwen Research and Gemma; "Built with Qwen" (Qwen2.5 3B); TII publication
    statement and Acceptable Use Policy (Falcon-H1); Gemma Prohibited Use Policy.
  - Falcon-H1: the license_link page lists several TII licenses and does not name Falcon-H1.
    The repos ship the newest general one (TII Falcon License, Dec 2024) with a header saying
    so; the link stays authoritative.
  - Fresh public history drops the prereg tags: docs/freeze-log.md lists each tag, commit,
    date, and frozen-file SHA-256 (all five unchanged). Paper appendix says so.

Paper in the public repo (decided 2026-12-05): the named preprint PDF ships at the root of the
public repo as `pocket-counsel.pdf`, linked from the README. Every public update must carry the
current paper: `cd paper && make release-pdf`, then commit the PDF. `scripts/export_public.py`
refuses to export when `paper/` has a commit newer than the PDF's.

Amended 2026-12-06: the public repo carries only the FINAL paper PDF. The 14-page draft was
removed from the public repo (the full draft is kept in private/paper-full-draft-2026-12-05/ and
tag paper-full-draft-2026-12-05). PUBLIC_FILES marks pocket-counsel.pdf "?" until the paper is
final; then: make release-pdf, make it a plain line, and restore the README link (a test checks
that the README links the PDF exactly when it is exported).

## 2026-12-06: leakage check rerun on the final sets (review item A9)

- The paper still quoted the M1 numbers (18 of 753 questions; 5 of 365 answerable items).
  Rerun on the final data: train = train_v1 questions + both oracle train step files
  (v0 and v1_applies); eval = dev_t2_t5_v0, test_t2_t5_v0, test_t1_v0.
- 13-gram report (`results/leak/ngram_report.txt`, scripts/leak_check.py): rule 3 = 0/0;
  test questions 20 of 679 share a 13-gram, all template wording; test section text 286 of 889.
- Gold check, now scripted (`scripts/leak_gold_check.py`, `results/leak/gold_check.json`):
  5 of 383 answerable test items repeated: t2-147abd190649, t2-d9939e62449d (18 USC 175c,
  as 2332g/2332h), t2-48f9b5c43776, t3-09885575a479, t3-cc0102847ea4 (18 USC 34, as 1716).
  Same causes as in M1. Kept. 22 items unlocated: 20 T4 condition spans that are template
  wording, 2 compound numbers ("twenty-five"); not counted either way.

## 2026-12-06: review items A9 (seeds), A10, A11/B2, B3

- T5 A outlier seeds (`scripts/t5a_seed_check.py`, `results/m3/t5a_seeds.json`): Gemma 3 270M s1 and
  SmolLM2 135M s0, s2 read a near-miss section and answer instead of abstaining. Jobs kept.
- Reliability table names the failing mark (A, Y) where there is no check mark.
- T3 strata, post hoc (`scripts/t3_strata.py`, `results/t42/t3_strata.json`): main T3 is 107/107
  same-chapter, Title 42 T3 is 27/30 cross-chapter. Models >= 1.5B, cross-chapter: page 1 0.83 (12
  items), later page 0.16 (13). Main T3, same models: 0.99. Scope and title cannot be separated.
- Seed-flip table for all types and models: `paper/tables/seed_flips.tex`.

## 2026-12-06: plan for the hybrid replay (review item C1), written before the first run

- Post hoc, from finished main-test logs; no GPU, no API. Rules in `scripts/hybrid_analysis.py`:
  disagree (three seeds), type (T4 detector trained on train_v1 questions only), either, and gold type
  (reference, not deployable). All 17 models. No rule or threshold is tuned on the test set.
- A policy helps if its score minus random escalation at the same rate has a 95% interval above 0.
- Whatever the result, all four policies are reported; the paper's hybrid claim follows the result.

## 2026-12-06: hybrid replay result (C1) and review items D1 to D4

- `results/hybrid/`: every policy beats random escalation in 17 of 17 models. Disagree: escalates 10 to
  56%, score 0.88 to 0.95, cheaper than the frontier agent in 10 models at 100% utilization, 1 at 50%,
  0 at 10%. Type: flags 61% of items, so it is not selective. Disagree misses shared errors (T2 para).
- Paper: new Appendix "Hybrid Escalation", a Discussion paragraph, and a shorter Conclusion and
  Introduction. The ablation summary is now only in the Discussion; the copies in the ablation and
  Further Discussion appendices are deleted. Eight related papers added, checked on the arXiv API.
- Main text ends on page 8. Not done: B1, C2, C3 (GPU).

## 2026-12-07: plan for B1 and C2 (review items), written before the first run

- Post hoc: not in any frozen plan. Evaluation only, no training, no API. Runner: `scripts/baseline_runner.py`.
- B1: the five knee models (MobileLLM-R1 950M, SmolLM2 360M, Qwen2.5 3B, Gemma 3 4B, Falcon-H1 3B), seed 0
  adapters, main test (479 items), one GPU smaller than the A100. Same cost formula as H4 (evaluation GPU-hours x
  price / utilization / solved). The A100 rows stay. The H4 verdict is not changed. One seed, so no seed mean.
- C2 (a), agent: the untrained model with the registered prompt, tools, step limit and token limits.
- C2 (b), rtr: the untrained model, one retrieval with the question as query, top 5 sections (one 4,000-character
  page each, the page with the search snippet), one answer or abstain call (`scripts/rtr_eval.py`).
- C2 models: Qwen2.5 3B, SmolLM2 1.7B, MobileLLM-R1 950M, Falcon-H1 3B. Greedy, one run each. Scorer unchanged.
- SmolLM2's chat template drops the tool definitions. In both C2 arms they are added to its system prompt
  (`--tools-in-prompt`), or the untrained model could not know the answer slots. B1 keeps the registered prompt.
- Reported whatever the result: score per type, share of valid calls, share of outputs cut off at 1,024 tokens
  (MobileLLM-R1 may spend them all in its think block; the limit is the same for every model), out-of-memory items.
- Pilot: 10 dev items per C2 job, for time and cost only. The prompts are not changed after the pilot; a bug fix
  is logged here. C2 starts only if spent plus projected cost is at most $40.
- Fix (2026-12-07, first B1 start failed before any item ran): the M3 adapter fetch looked for `<job>/` in the HF
  repo; the folders are `m3/<job>/`. `t42_runner.fetch_cmd` fixed, and `adapters_hub.py fetch` now fails when no
  weights arrive. The hours of the failed start are removed, so they are not in the B1 timing.
- Change (2026-12-07, after three B1 jobs, before any C2 item): the A6000 instance is about 3 times slower per new
  token than the A100, for small models too, while the time per prompt token is about equal. So the limit is
  probably the host or the GPU connection, not the card; B1 must be reported as this rented setup. C2 (no timing
  claim) moves to an A100 with 3 processes (`--workers 3 --tag a100`): results/baselines-a100. Items that run out
  of memory next to other processes run again alone. B1 stays on the A6000, one job at a time. Cap: $34 for the
  A100, so both stay near the $40 plan.

## 2026-12-09: B1 and C2 results, added to the paper

- Done: B1 on the RTX A6000 (results/baselines, seed 0 of the five knee models), C2 on the A100 (results/baselines-a100,
  eight jobs, 479 items each, no infra_failed). Analysis: `scripts/baseline_analysis.py` -> results/baselines/summary.json
  and report.md (score as in m4_analysis; trained points equal results/ext exactly, checked by the script).
- C2: untrained scores 0.000 to 0.244; gain from fine-tuning 0.63 to 0.75, every 95% interval above 0.57. SmolLM2 1.7B
  and MobileLLM-R1 950M score 0 in both arms (valid calls at most 0.02; MobileLLM-R1 cut off on 0.99 of rtr calls).
- B1: A6000 runs 2.9 to 3.2 times as long; $/solved at 100% within $0.0005 of the A100, break-even within 5 points.
  The H4 verdict is unchanged.
- Runner change during C2 (2026-12-07): two Falcon-H1 parts at once ran out of memory, and one Qwen2.5 rtr part failed to
  load next to them. All those items ran again alone (rerun_alone in runs.jsonl). `merge` now keeps items that already ran
  alone, so a restart cannot drop them.
- Not used: the A6000 also ran the C2 pilot and c2-rtr-Qwen2.5-3B-Instruct after B1 (the stop watcher was not set up).
  These rows stay in results/baselines/runs.jsonl; the paper uses only the A100 C2 rows.
- Paper: appendix "Untrained Baselines and a Second GPU" (Tables baselines, b1), one pointer sentence each in Main Curve
  and H4, a limitations sentence, item 7 in the plan-change list. Fixed: the appendix said every model sees the tool
  definitions; SmolLM2 and Gemma 3 do not. To stay at 8 pages, the conclusion's hybrid sentence and one Discussion
  sentence (the 140M data result, still in the ablations section) were shortened or cut.
- Decided with Mandar: the paper uses these four C2 models now; C2 for the other 13 models is planned next (estimate
  before any GPU time).

## 2026-12-09: plan for C2 on the other 13 models, written before any run

- Same two arms, prompts, limits, scorer and rules as the four-model C2 (entry of 2026-12-07). Runner:
  `scripts/baseline_runner.py pilot c2 --models rest --tag rest --workers 3` on one A100 80GB:
  results/baselines-rest, logs on the HF branch baselines-rest.
- Models: Qwen2.5 0.5B, 1.5B, 7B; SmolLM2 135M, 360M; Gemma 3 270M, 1B, 4B; MobileLLM-R1 140M, 360M;
  Falcon-H1 0.5B, 1.5B, 7B. Gemma 3 and SmolLM2 get the tool definitions in the system prompt (`tools_text`
  detects that their templates drop them). CPU check on 2 dev items, Gemma 3 270M, both arms: runs end to end.
- Runner changes from the four-model run: one Falcon-H1 part at a time (MAX_FALCON = 1; two Falcon-H1 3B parts ran
  out of memory); a part that fails next to others runs again once, alone, at the end, instead of stopping the run.
- Estimate (from the four-model C2 hours, scaled by each model's main-sweep eval hours): about 113 GPU step-hours,
  about $70 to $130 on the A100, 3 to 5 days. Falcon-H1 about 55 h, MobileLLM-R1 140M and 360M about 24 h.
- Order: pilot only first (10 dev items per job, for time and cost). Mandar decides the cap from the pilot
  projection before c2 starts.
- Paper: the four-model C2 stays the main baseline table; the 13 models are added to it, or to a second table,
  when they are done. No verdict depends on them.

## 2026-12-09: review item C3 not done

- C3 (one family trained with trajectories that reword the query and read a differently worded hit
  before abstaining) is left out of this submission. Mandar's decision. Planned scope was Falcon-H1
  0.5B/1.5B/3B, 3 seeds, about 45 GPU-hours.
- The paper keeps it as future work (conclusion: "trajectories that reword a search").

## 2026-12-12: C2 for all 17 models, added to the paper

- The 13-model run (results/baselines-rest, HF branch baselines-rest) finished 2026-12-12, 26 of 26 jobs; A100
  deleted. Cost about $86. The four Qwen2.5 7B agent parts ran out of memory while loading next to a Falcon-H1
  part and passed when rerun alone. No prompt or code changed after the pilot.
- scripts/baseline_analysis.py now covers all 17 models; the four earlier models' numbers are unchanged.
- Result: best untrained score 0.364 (Qwen2.5 7B, retrieve-then-read; trained 0.833). Gain over the better
  untrained setting 0.47 to 0.83, every 95% interval above 0.42. 10 of 17 models solve no item in either
  setting; only the five models of 3B or more and Qwen2.5 1.5B score above 0.01.
- Paper: the baseline table is now one row per model (per-type scores and cut-off in report.md); the appendix
  text, the main-text sentence (Results), the limitation, and plan-change item 7 are updated. Main text still
  ends on page 8.

## 2026-12-31: graded reliability (reliability score S, gap closed G), addendum rel-v1

- Mandar: a yes/no reliability answer cannot say how reliable a model is (a model can be "reliable at 70% or
  90%"). Add a graded answer and lead the reliability results with it. Keep marks A and Y and the H2 verdict.
- The frozen files (preregistration-v0.md, reliable-definition-draft.md) stay unchanged: they are public with
  published SHA-256 hashes (docs/freeze-log.md). The new reading is addendum docs/preregistration-rel-v1.md
  (post hoc, tag prereg-rel-v1) and a row in docs/deviations.md.
- Reliability score S = the registered score (mean of T2 to T5 success_recovered, equal weight). Mandar chose
  one combined score over per-type scores. T1 is out: it is a diagnostic, and the frontier and untrained runs
  have no T1 items.
- Gap closed G = (S_trained - S_untrained) / (S_frontier - S_untrained); S_untrained = the better C2 setting.
- Rejected: G per type. Untrained 3B+ models already abstain correctly on T5 (Qwen2.5 7B 0.96 vs frontier
  0.94), so the T5 denominator is near 0 or negative: undefined for Qwen2.5 7B, interval -1.33 to 2.50 for
  Gemma 3 4B. Per type we report only trained / frontier as the caveat.
- Why keep the marks (Mandar agreed): A is absolute and per type, G is relative and averaged; Y is the only
  safety measure (unsupported claims); the marks are the registered H2 test.
- Result (scripts/reliability_score.py, results/reliability): S 0.61 to 0.90 (frontier 0.97); G 0.63 to 0.91;
  Falcon-H1 3B G 0.87 [0.81, 0.93], Qwen2.5 3B 0.85 [0.79, 0.91]. T4 is the weakest type for all 17 models.
- Paper: S and G are two new columns of the reliability table; Results 4.2 opens with them, then the H2 test;
  plan-change item 8. To stay at 8 pages: the definition sits in Results, the held-out-template note moved
  into 4.2 (heading dropped), and repeated sentences on the frontier bar and the H4 verdict were merged.
