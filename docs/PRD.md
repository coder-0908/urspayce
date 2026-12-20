# PRD — RAG Answer Quality Lab

| | |
|---|---|
| **Status** | Draft v0.1 — pre-implementation |
| **Related docs** | [DECISION](DECISION.md) · [FLOW](FLOW.md) · [ARCHITECTURE](ARCHITECTURE.md) · [CONSTRAINTS](CONSTRAINTS.md) · [TECH_STACK](TECH_STACK.md) · [BUG](BUG.md) · [README](../README.md) |
| **Nothing in this document claims that a feature exists or that any result has been measured.** | |

---

## 1. Project Overview

RAG Answer Quality Lab is a Python application that answers questions over a curated collection of 20–30 documents (PDF, TXT, Markdown) using Retrieval-Augmented Generation, **and measures how good those answers actually are**. It has two halves:

1. **A RAG question-answering system** — ingest documents, retrieve relevant passages (dense, BM25, hybrid), generate grounded answers with citations, and abstain when the corpus does not contain the answer.
2. **An evaluation and experimentation harness** — a versioned question set run automatically against the pipeline, producing retrieval Hit-Rate@k, answer faithfulness, abstention accuracy, latency and token usage, so that chunk size, top-k, and retrieval strategy can be compared with evidence instead of intuition.

The evaluation half is the core of the project; the QA system is the system under test.

## 2. Problem Statement

LLMs can produce fluent but unsupported answers. RAG reduces this by supplying retrieved passages as context, but a RAG pipeline can still fail in ways that are invisible without measurement:

- the right passage is never retrieved (retrieval failure);
- the right passage is retrieved but split across chunk boundaries (chunking failure);
- the model ignores or goes beyond the context (faithfulness failure);
- the model answers when it should abstain, or abstains when the answer is present;
- citations point to passages that do not support the claim.

Most tutorial RAG projects stop at "it returns an answer". This project treats **quality as the deliverable**: define metrics precisely, run them reproducibly, compare configurations, and document real failures.

## 3. Product Vision

A small, trustworthy, reproducible lab where a developer can change one RAG parameter, press one command, and see — with confidence intervals and example failures — whether the change helped.

## 4. Objectives

| ID | Objective | Measurable outcome |
|---|---|---|
| O1 | Working end-to-end RAG QA over ≥ 20 documents | Corpus of 20–30 documents ingested; questions return cited answers via UI and CLI |
| O2 | Correct, reproducible retrieval evaluation | Hit-Rate@3/5/10 at **document level and chunk level**, computed from a versioned dataset; re-running with the same config reproduces retrieval metrics exactly |
| O3 | Defensible faithfulness evaluation | Judge prompt documented; judge agreement with human labels measured on a calibration subset (≥ 20 answers) and reported with its limitations |
| O4 | Controlled experiments | Experiments 1–3 (mandatory) executed from config files; results stored as JSON/CSV |
| O5 | Honest failure analysis | ≥ 8 real failure cases documented, covering ≥ 5 of the 8 failure categories in §7.G |
| O6 | Professional presentation | Clean Streamlit app (chat + dashboard), README, and documentation set |

## 5. Target Users and Personas

**P1 — Maya, ML/AI engineer (primary).** Builds RAG systems at work; wants a harness to test chunking/retrieval changes. Cares about reproducibility, metric definitions, and cost. Uses CLI and dashboard.

**P2 — Dev, technical reviewer / hiring manager (primary for portfolio value).** Skims the repository for engineering judgement. Cares about clear architecture, honest evaluation, tests, and documented trade-offs. Reads README first and may run the app once.

**P3 — Sam, analyst / domain user (secondary).** Wants answers from a document set with sources he can verify. Uses only the chat UI. Cares about citations and about the system saying "I don't know" rather than guessing.

## 6. User Stories

| ID | As a… | I want to… | So that… | Scope |
|---|---|---|---|---|
| US-01 | Sam | upload a PDF/TXT/MD file | it becomes searchable | MVP |
| US-02 | Sam | see which documents are indexed and delete one | I control the corpus | MVP |
| US-03 | Sam | ask a question and get an answer with citations (file, page) | I can verify claims | MVP |
| US-04 | Sam | see the retrieved chunks and scores | I understand why the answer was given | MVP |
| US-05 | Sam | get "insufficient information" when the corpus lacks the answer | I am not misled | MVP |
| US-06 | Maya | choose retrieval strategy, top-k, and chunk config | I can explore behaviour | MVP |
| US-07 | Maya | run the full evaluation with one command | I get comparable metrics | MVP |
| US-08 | Maya | run a named experiment from a config file | results are reproducible | MVP |
| US-09 | Maya | see Hit-Rate and faithfulness per configuration with charts | I can compare quickly | MVP |
| US-10 | Maya | inspect failed queries with retrieved context and answer | I can diagnose root causes | MVP |
| US-11 | Maya | compare with/without reranking | I know whether the extra latency pays off | Advanced |
| US-12 | Maya | see confidence intervals on metric differences | I do not over-read small differences | Advanced |
| US-13 | Dev | read documented limitations of the judge | I trust the reported numbers appropriately | MVP |
| US-14 | Maya | see token usage and estimated cost per run | I stay within budget | MVP (collected) / Advanced (dashboard) |

## 7. Functional Requirements

Priority: **M** = MVP, **A** = Advanced.

### A. Document Ingestion

| ID | Requirement | Pri |
|---|---|---|
| FR-ING-01 | Accept `.pdf`, `.txt`, `.md` uploads (UI) and directory ingestion (CLI). Reject other types with a clear message. | M |
| FR-ING-02 | Extract text; for PDFs extract per page (PyMuPDF) and preserve page numbers (1-based). | M |
| FR-ING-03 | Assign `doc_id` = first 12 hex chars of SHA-256 of file bytes. Same bytes ⇒ same `doc_id`. | M |
| FR-ING-04 | Prevent duplicates: ingesting a file whose `doc_id` exists is a no-op that reports "already indexed". | M |
| FR-ING-05 | Chunk text with configurable `chunk_size` (tokens) and `chunk_overlap` (tokens); chunks never cross page boundaries. | M |
| FR-ING-06 | Persist for every chunk: text, embedding, `chunk_id`, `doc_id`, `filename`, `page`, `chunk_index`, `char_start`, `char_end`, `token_count`, chunk-config id. | M |
| FR-ING-07 | Delete a document: remove all its chunks from every collection and its registry row. | M |
| FR-ING-08 | Re-index: rebuild chunks/embeddings from stored extracted text with a new chunk configuration without re-uploading files. | M |
| FR-ING-09 | Corrupted, empty, password-protected, image-only, or unsupported files produce a typed error, are skipped, and never abort a batch. Image-only PDFs are reported as "no extractable text (OCR out of scope)". | M |
| FR-ING-10 | Ingestion is atomic per document: a failure leaves no partial chunks. | M |

### B. Embeddings and Vector Storage

| ID | Requirement | Pri |
|---|---|---|
| FR-EMB-01 | Embed chunks and queries with the same configured model (initial: `sentence-transformers/all-MiniLM-L6-v2`), L2-normalized, cosine space. | M |
| FR-EMB-02 | Store embeddings + metadata in ChromaDB (persistent). One collection per (embedding model, chunk config). | M |
| FR-EMB-03 | Record `token_count` and a `truncated_by_embedder` flag per chunk (see DEC-004). | M |
| FR-EMB-04 | Fail fast with a clear error if the stored collection's embedding model/dimension differs from the configured one. | M |

### C. Retrieval

| ID | Requirement | Pri |
|---|---|---|
| FR-RET-01 | Dense retrieval (cosine over Chroma). | M |
| FR-RET-02 | BM25 retrieval over the same chunks (`rank_bm25`). | M |
| FR-RET-03 | Hybrid retrieval via Reciprocal Rank Fusion of dense + BM25 candidate lists. | M |
| FR-RET-04 | Configurable `top_k` (any integer 1–20; experiments use 3/5/10). | M |
| FR-RET-05 | All retrievers implement one `Retriever` interface; strategy is selected by name from config. | M |
| FR-RET-06 | Optional cross-encoder reranking of the hybrid candidate pool. | A |

### D. Answer Generation

| ID | Requirement | Pri |
|---|---|---|
| FR-GEN-01 | Build a prompt containing the question and numbered context blocks `[S1]…[Sk]`, each mapped internally to a `chunk_id`. | M |
| FR-GEN-02 | Instruct the model to use only the context, cite sources by `[S#]`, and abstain when context is insufficient. | M |
| FR-GEN-03 | Model returns structured JSON: `answer`, `sufficient_context` (bool), `citations` (list of `S#`). Parse failure triggers one repair retry, then a typed error. | M |
| FR-GEN-04 | Map `S#` → `chunk_id` → (filename, page). Citations referring to labels not in the context are flagged invalid and removed from the display. | M |
| FR-GEN-05 | LLM provider behind an `LLMClient` interface; provider/model selected by environment variables. | M |
| FR-GEN-06 | Timeouts, rate limits (HTTP 429) and transient errors handled with bounded exponential backoff with jitter; terminal failures surface as a typed error, shown in the UI and recorded per-query in evaluation runs (never crash a run). | M |
| FR-GEN-07 | Record per-call latency and token usage reported by the provider. | M |

### E. Evaluation Harness

| ID | Requirement | Pri |
|---|---|---|
| FR-EVAL-01 | Load and validate a versioned dataset (schema in ARCHITECTURE §9) of 50–100 questions. | M |
| FR-EVAL-02 | **Hit-Rate@k, document level**: a query hits if any of its top-k retrieved chunks belongs to an expected document. | M |
| FR-EVAL-03 | **Hit-Rate@k, chunk level**: a query hits if any top-k chunk covers ≥ 50 % (configurable) of at least one evidence span. | M |
| FR-EVAL-04 | Report Hit-Rate@3, @5, @10, from a single top-10 ranking per query. | M |
| FR-EVAL-05 | **Faithfulness** via a documented LLM-as-judge (claim extraction + support verdicts). Score = supported claims / total claims, per answer; mean over answered questions. | M |
| FR-EVAL-06 | **Abstention accuracy**: on unanswerable questions, fraction where the system abstains; on answerable ones, report over-abstention rate. | M |
| FR-EVAL-07 | Record latency (retrieval, generation, judge) and token usage per query and per run. | M |
| FR-EVAL-08 | One failed query (API error, parse error) never aborts a run; it is logged with its error and excluded from the relevant denominator with the exclusion count reported. | M |
| FR-EVAL-09 | Cache LLM calls keyed by hash(provider, model, params, prompt) so re-runs are cheap and reproducible. | M |
| FR-EVAL-10 | Optional metrics: answer relevancy, context precision/recall, RAGAS cross-check, bootstrap confidence intervals. | A |
| FR-EVAL-11 | Judge calibration: a script that compares judge verdicts to ≥ 20 human-labelled answers and reports agreement. | M |

### F. Experimentation

| ID | Requirement | Pri |
|---|---|---|
| FR-EXP-01 | Experiments defined in TOML files under `experiments/configs/`. | M |
| FR-EXP-02 | Exp 1 — chunk size 300 / 500 / 800 tokens (overlap = 10 % of size). | M |
| FR-EXP-03 | Exp 2 — top-k 3 / 5 / 10. | M |
| FR-EXP-04 | Exp 3 — dense / BM25 / hybrid. | M |
| FR-EXP-05 | Exp 4 — hybrid with vs. without cross-encoder reranker. | A |
| FR-EXP-06 | Each run writes an immutable directory `experiments/results/<run_id>/` with config, per-query records, summary, and environment metadata (git commit, dataset version/hash, model names, prompt version). | M |
| FR-EXP-07 | `report` command produces comparison tables (CSV) and charts (PNG/HTML) from stored runs only. No value is typed by hand. | M |

### G. Failure Analysis

| ID | Requirement | Pri |
|---|---|---|
| FR-FA-01 | Dashboard lists failed queries per run with filters (retrieval miss, unfaithful, wrong abstention, invalid citation, API error). | M |
| FR-FA-02 | `docs/FAILURE_ANALYSIS.md` documents each real failure with the seven fields in the template in [BUG.md](BUG.md#failure-case-template). | M |
| FR-FA-03 | Each proposed improvement is labelled *verified* or *unverified*; "verified" requires a stored experiment run ID. | M |

Failure categories to cover: chunk boundaries, ambiguous queries, missing information, incorrect retrieval, irrelevant context, hallucination, incorrect citation, API failure.

### H. Frontend (Streamlit)

| ID | Requirement | Pri |
|---|---|---|
| FR-UI-01 | Chat page: upload, indexed-document list with delete, question box, answer, citations (filename + page), expandable retrieved chunks with score and rank, retrieval metadata (strategy, k, latency). | M |
| FR-UI-02 | Sidebar controls for strategy and top-k (chunk config limited to existing collections). | M |
| FR-UI-03 | Dashboard: run history table, run selector, Hit-Rate@k (doc and chunk), faithfulness, abstention, latency, tokens/cost; experiment comparison charts; failed-query explorer. | M |
| FR-UI-04 | Dashboard is read-only over stored run artefacts; it does not launch paid evaluations in MVP. | M |
| FR-UI-05 | Trigger evaluation from the dashboard with a cost estimate and confirmation. | A |

## 8. Non-Functional Requirements

| ID | Requirement | Target (to be validated, not yet measured) |
|---|---|---|
| NFR-01 | Hardware | Runs on a CPU-only laptop, 8 GB RAM, no GPU |
| NFR-02 | Ingestion throughput | 30 documents (~900 pages) indexed in < 15 min on reference laptop |
| NFR-03 | Retrieval latency | Dense/BM25/hybrid retrieval p95 < 500 ms for ≤ 10⁴ chunks, excluding LLM |
| NFR-04 | Reproducibility | Same config + dataset + cache ⇒ byte-identical retrieval results and identical metrics |
| NFR-05 | Resilience | 0 unhandled exceptions from corrupt/empty/unsupported files and from LLM 429/timeout during evaluation |
| NFR-06 | Security | No secrets in repo or logs; `.env` git-ignored; upload size limit (default 25 MB) |
| NFR-07 | Code quality | Type hints on all public functions; `ruff` and `mypy` clean; unit-test coverage ≥ 80 % of `src/` excluding network calls |
| NFR-08 | Observability | Structured logs (JSON lines) per run; every LLM call logged with latency and token usage (no prompt content at INFO level) |
| NFR-09 | Extensibility | Adding a retriever / LLM provider / embedder requires adding one module and one registry entry, no pipeline edits |
| NFR-10 | Cost control | A full mandatory experiment suite fits a budget declared in `.env` (`MAX_RUN_COST_USD`, soft limit with confirmation) |

## 9. Core Features Summary

Ingestion pipeline · Chroma vector store · three retrieval strategies · grounded generation with citations and abstention · custom evaluation harness (Hit-Rate@k, faithfulness, abstention, latency, tokens) · config-driven experiments · failure analysis workflow · Streamlit chat + dashboard.

## 10. Metric Feasibility Assessment

| Metric | Needs LLM? | Needs labels? | Cost | Verdict |
|---|---|---|---|---|
| Hit-Rate@3/5/10 (doc + chunk) | No | Evidence quotes | ~0 | **Mandatory** |
| Faithfulness | Yes (judge) | No | 1 judge call / answered query | **Mandatory** |
| Abstention accuracy | No (uses `sufficient_context` flag) | `answerable` flag | 0 | **Collected by default** |
| Latency | No | No | 0 | **Collected by default** |
| Token usage / cost | No (provider usage metadata) | No | 0 | **Collected by default** |
| Context precision@k (span-based) | No | Evidence quotes | 0 | Advanced — cheap, computed from the same data as chunk Hit-Rate |
| Context recall (span-based) | No | Evidence quotes | 0 | Advanced — fraction of evidence spans covered by top-k |
| Answer relevancy | Yes | No | 1+ calls (RAGAS also needs embeddings) | Advanced / optional |
| RAGAS faithfulness cross-check | Yes (several calls per query) | No | High | Advanced — subset only (e.g., baseline run) |
| Answer correctness vs. expected answer | Yes | Expected answers | 1 judge call | Considered; **not in MVP** (expected answers are stored so it can be added) |

Span-based context precision/recall are LLM-free and deterministic; this is why they are preferred over RAGAS' LLM-based variants for this project.

## 11. Out of Scope

- OCR for scanned PDFs; table/figure understanding; multimodal retrieval.
- Multi-user accounts, authentication, role-based access, multi-tenancy.
- Fine-tuning embedding or generation models.
- Conversational memory / multi-turn query rewriting (each question is independent in v1).
- Streaming token output, agentic/tool-using flows, web search.
- Production-scale vector infrastructure (> ~10⁵ chunks), HA deployment.
- A guarantee of "no hallucination" — the system measures and reduces it.

## 12. MVP Scope vs Advanced Scope

**MVP:** FR marked M — ingestion (3 formats), dense + BM25 + hybrid, Gemini-backed generation (via provider interface) with citations/abstention, Hit-Rate@k (doc + chunk), faithfulness judge + calibration, abstention/latency/token collection, Experiments 1–3, Streamlit chat and read-only dashboard, unit + integration tests, documentation set.

**Advanced:** reranking and Exp 4, RAGAS cross-check, span-based context precision/recall, answer relevancy, bootstrap CIs and paired significance tests, closed-book baseline (no retrieval) to estimate parametric-knowledge leakage, dashboard-triggered runs, Docker, hosted demo, CI on GitHub Actions.

## 13. Acceptance Criteria (project level)

1. Corpus manifest lists 20–30 documents with source and licence; every file hash is recorded.
2. Dataset `v1.0.0` has ≥ 50 validated questions; ≥ 15 % unanswerable; every answerable question has ≥ 1 evidence quote that resolves in the extracted text of its document; validation script passes.
3. Re-ingesting an identical file adds 0 chunks; deleting a document leaves 0 chunks with its `doc_id` in every collection.
4. `python -m src.cli eval --config experiments/configs/baseline.toml` completes on the full dataset and writes all run artefacts, even if some LLM calls fail.
5. Hit-Rate@3 ≤ @5 ≤ @10 for every run (monotonicity check in tests); doc-level ≥ chunk-level.
6. Experiments 1–3 executed; comparison tables are generated from stored runs.
7. Judge calibration report exists with raw agreement on ≥ 20 human-labelled answers.
8. ≥ 8 failure cases documented with all seven fields.
9. `pytest` passes; no secrets in git history.
10. README commands run as written on a clean clone.

## 14. Success Metrics

No numeric Hit-Rate or faithfulness target is fixed in advance — setting one before a baseline exists would be arbitrary. Targets for "improvement" experiments are set **after** the baseline run and recorded in the experiment config.

Process metrics (checkable): dataset size and balance; number of configurations evaluated (≥ 8 generation runs + the retrieval-only grid); number of verified failure fixes; calibration agreement reported; documented limitations section present; reproducibility test passing.

## 15. Risks and Assumptions

**Assumptions** (full list in CONSTRAINTS.md): A free/low-cost LLM API tier is sufficient for ~10³ calls (to be verified against current provider limits); a 20–30 document corpus with permissive licensing can be assembled; the author can hand-write ≥ 50 questions with verified evidence; CPU embedding is fast enough.

**Top risks:** (1) all-MiniLM-L6-v2 truncates inputs beyond its max sequence length, confounding the chunk-size experiment (DEC-004, RISK-CHK-002); (2) small dataset ⇒ wide confidence intervals; (3) LLM judge bias and noise; (4) API quota/cost; (5) evaluation-set contamination by the LLM's own pretraining knowledge; (6) PyMuPDF AGPL licence implications. See [BUG.md](BUG.md).

## 16. Future Roadmap (post-v1)

Multi-turn query rewriting · OCR ingestion · alternative embedders (e.g., a 512-token model) and a head-to-head embedder experiment · query expansion / HyDE · parent-document retrieval · metadata filtering · local LLM provider (Ollama) · automatic dataset augmentation with human review · CI-gated regression evaluation · hosted demo.

---

# Appendix A — Implementation Roadmap

Effort estimates assume one developer at ~10–15 h/week and are **assumptions**, not measurements.

### Phase 1 — Research and document collection
- **Tasks:** define corpus selection criteria (permissive licence, text-extractable, topic coherence, *not* so famous that the LLM knows it by heart); collect 20–30 documents; write `MANIFEST.csv` (filename, title, source URL, licence, SHA-256, pages); draft 15 pilot questions; pin Python/library versions.
- **Dependencies:** none.
- **Deliverables:** `data/raw_documents/`, `MANIFEST.csv`, draft question list, resolved OQ-1 (corpus topic).
- **Acceptance:** every document has a recorded licence; every PDF has extractable text (spot-checked); manifest hash recorded.
- **Complexity:** M (≈ 12–20 h). **Blockers:** licence ambiguity; scanned PDFs; corpus too homogeneous for ambiguous/unanswerable questions.

### Phase 2 — Ingestion and chunking
- **Tasks:** loaders (PDF/TXT/MD); document registry (SQLite); recursive token-aware chunker; duplicate detection; typed errors; processed-text cache; unit tests with fixtures (including corrupt/empty files).
- **Dependencies:** Phase 1 documents.
- **Deliverables:** `src/ingestion/*`, `data/processed_documents/*.json`, tests.
- **Acceptance:** FR-ING-01…10 pass in tests; chunker property tests (no empty chunks, overlap correct, no page crossing, terminates).
- **Complexity:** M (≈ 12 h). **Blockers:** PDF reading-order issues; tokenizer/offset mapping bugs.

### Phase 3 — Embeddings and vector database
- **Tasks:** `Embedder` interface + SentenceTransformer impl; `VectorStore` interface + Chroma impl; collection naming; dimension/model guard; truncation flagging; delete and re-index.
- **Dependencies:** Phase 2.
- **Deliverables:** `src/embeddings/*`, `src/retrieval/vector_store.py`, integration test indexing fixtures.
- **Acceptance:** FR-EMB-01…04; delete leaves no orphans; model-mismatch raises typed error; chunks reload after process restart.
- **Complexity:** S–M (≈ 8 h). **Blockers:** PyTorch install size; Chroma metadata type restrictions.

### Phase 4 — Retrieval and RAG generation
- **Tasks:** Dense, BM25, Hybrid (RRF) retrievers; retriever factory; `LLMClient` + Gemini implementation + cache + retry; prompt templates (versioned); generator with JSON parsing and citation mapping; `RAGPipeline`; CLI `query`.
- **Dependencies:** Phase 3; API key.
- **Deliverables:** `src/retrieval/*`, `src/generation/*`, `src/pipeline.py`, `src/cli.py`.
- **Acceptance:** FR-RET-01…05, FR-GEN-01…07; unit tests with a fake LLM; manual smoke test on 10 questions; invalid citation handling tested.
- **Complexity:** M–L (≈ 16 h). **Blockers:** rate limits; malformed JSON; abstention prompt calibration (use `dev` split only).

### Phase 5 — Evaluation harness
- **Tasks:** dataset schema + validator; evidence-span resolver; doc/chunk Hit-Rate; abstention metric; faithfulness judge; calibration script and 20 human labels; run runner with per-query error capture; run artefact writer; stats helpers.
- **Dependencies:** Phase 4; final question set (author ≥ 50 questions here; freeze as `v1.0.0`).
- **Deliverables:** `src/evaluation/*`, `data/evaluation/dataset_v1.0.0.json`, calibration report, baseline run.
- **Acceptance:** FR-EVAL-01…09, 11; metric unit tests with hand-computed toy cases; rerun determinism test; dataset validator passes.
- **Complexity:** L (≈ 24 h, dominated by dataset authoring). **Blockers:** evidence quotes failing to resolve after normalisation; judge unreliability.

### Phase 6 — Retrieval experiments and failure analysis
- **Tasks:** experiment configs; retrieval-only grid (chunk × strategy); generation runs for the 8 OFAT configurations; optional reranker (Exp 4); report generation; triage failures; propose and test fixes on the `dev` split before confirming on `test`; write `FAILURE_ANALYSIS.md`.
- **Dependencies:** Phase 5 (frozen dataset).
- **Deliverables:** `experiments/results/*`, comparison tables/charts, failure analysis document.
- **Acceptance:** FR-EXP-01…07, FR-FA-01…03; ≥ 8 real failure cases; every claim in README results traceable to a run ID.
- **Complexity:** M–L (≈ 20 h). **Blockers:** API budget; discovering that chunk size > embedder max length confounds Exp 1 (planned mitigation in DEC-004).

### Phase 7 — Frontend and dashboard
- **Tasks:** `app/main.py` navigation; chat page; dashboard page; cached resource loading (`st.cache_resource`); session-state handling; error display.
- **Dependencies:** Phases 4–6 artefacts.
- **Deliverables:** `app/main.py`, `app/chatbot.py`, `app/dashboard.py`.
- **Acceptance:** FR-UI-01…04; manual test script (upload, duplicate upload, delete, ask, abstain case, API-key-missing case); no model reload per rerun.
- **Complexity:** M (≈ 16 h). **Blockers:** Streamlit rerun semantics; concurrent Chroma access.

### Phase 8 — Testing, deployment, documentation
- **Tasks:** raise coverage, integration tests, lint/type checks, secrets scan, (optional) Dockerfile and CI, finalise README with real results and screenshots, update all docs for drift.
- **Dependencies:** Phases 1–7.
- **Deliverables:** passing test suite, tagged release `v1.0.0`, updated docs.
- **Acceptance:** Project acceptance criteria §13 all satisfied; clean-clone install verified.
- **Complexity:** M (≈ 12 h). **Blockers:** deployment host memory limits; doc drift.
