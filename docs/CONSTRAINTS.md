# CONSTRAINTS.md — Project Constraints and Assumptions

Related: [PRD](PRD.md) · [DECISION](DECISION.md) · [TECH_STACK](TECH_STACK.md) · [BUG](BUG.md)

Principle: **no unlimited compute, no unlimited API budget, no unlimited time.** Figures marked *(estimate)* are planning numbers to be replaced by measurements; figures marked *(verify)* depend on third-party terms that change and must be re-checked at implementation time.

---

## 1. Technical Constraints

| ID | Area | Constraint | Implication |
|---|---|---|---|
| C-HW-1 | Hardware | Target: CPU-only laptop, 8 GB RAM, ~10 GB free disk | No GPU-dependent components in MVP; embedding batch size configurable; avoid loading multiple large models at once |
| C-HW-2 | Hardware | PyTorch (pulled in by sentence-transformers) is a multi-hundred-MB install; CPU wheels recommended | README documents CPU install; hosted free tiers may not fit |
| C-EMB-1 | Embedder | all-MiniLM-L6-v2: default max sequence 256 word-pieces, hard limit 512, English-oriented, 384-dim | Chunks > limit are truncated for dense retrieval; handled per DEC-004; 800-token chunks always exceed the hard limit |
| C-EMB-2 | Embedder | CPU embedding speed unknown for this machine | Measure in Phase 3; expectation: minutes, not hours, for ~10³–10⁴ chunks *(estimate)* |
| C-DOC-1 | Corpus size | 20–30 documents; planning assumption ~30 pages each ⇒ ~900 pages ⇒ roughly 10³–10⁴ chunks depending on chunk size *(estimate)* | Design for ≤ 10⁴ chunks; in-memory BM25 acceptable |
| C-DOC-2 | Upload | Default max 25 MB per file; text-extractable PDFs, TXT, MD only | OCR, DOCX, HTML out of scope |
| C-PDF-1 | PDF extraction | Layout-dependent: columns, tables, footnotes, equations and figures extract poorly; no OCR | Corpus must be inspected; tables are not reliably searchable |
| C-DB-1 | Vector DB | Chroma embedded mode; metadata scalar and non-null; API/storage may change across versions; not designed for concurrent multi-process writes | Pin version; single-writer discipline; rebuild from `processed_documents/` is always possible |
| C-RET-1 | BM25 | In-memory index, rebuilt on change; simple tokenisation | Fine at this scale; documented in DEC-008 |
| C-LLM-1 | LLM | Token limits per request and per minute/day *(verify)* | k=10 × 800-token chunks ≈ 8k context tokens plus prompt; pre-flight check |
| C-LLM-2 | LLM | Provider rate limits (requests/min, tokens/min, requests/day) *(verify)* | Retry with backoff; sequential or low-concurrency evaluation; resumable runs |
| C-LLM-3 | LLM | Non-determinism even at temperature 0; model versions may be updated or deprecated by the provider | Cache; record exact model ID per run; note that old runs may not be re-creatable without the cache |
| C-EVAL-1 | Evaluation | LLM-judge faithfulness is an estimate, not ground truth (see DEC-012 limitations) | Report with calibration agreement and caveats |
| C-EVAL-2 | Evaluation | ~50–100 questions ⇒ wide confidence intervals (≈ ±11 pp at 80 %, n = 50, normal approximation) | Report n; do not over-interpret small differences |
| C-EVAL-3 | Evaluation | Chunk size experiment confounded by embedder truncation | See DEC-004; report truncated fraction |

## 2. Business / Product Constraints

| ID | Constraint |
|---|---|
| C-BIZ-1 | Portfolio project: success = clarity, rigour and honesty of evaluation more than raw accuracy. |
| C-BIZ-2 | Scope is bounded by a single developer; no multi-user features, authentication, or SLAs. |
| C-BIZ-3 | All published numbers must come from stored runs; no marketing-style claims. |
| C-BIZ-4 | The corpus must be redistributable or at least linkable (see Legal) so that others can reproduce experiments. |
| C-BIZ-5 | The MVP must stay demonstrable if API access is lost (fake LLM + cached runs allow the dashboard and tests to work offline). |

## 3. Operational Constraints

| ID | Constraint |
|---|---|
| C-OPS-1 | Time *(assumption)*: one developer, ~10–15 h/week, ~8–10 weeks; Phase estimates in PRD Appendix A total ≈ 120–130 h. |
| C-OPS-2 | Development environment: Python 3.11 virtual environment, Git/GitHub, Windows/macOS/Linux; commands avoid shell-specific syntax where possible. |
| C-OPS-3 | Cost budget: set by the developer in `.env` (`MAX_RUN_COST_USD`); a full mandatory experiment suite is estimated at ≈ 480 generation calls + ≈ 480 judge calls (8 generation configs × 60 questions) — see formula below. |
| C-OPS-4 | Deployment: local-first; hosted demo optional (ephemeral disk, memory limits, no auth). |
| C-OPS-5 | Evaluation runs are sequential by default to respect rate limits; a full run is expected to take minutes to tens of minutes depending on provider latency *(estimate)*. |

**Back-of-envelope token budget** *(estimate, 60 questions, input tokens only)*: context tokens per generation ≈ k × chunk_size + ~300 overhead. Sum across the 8 generation configs of k × size = 2500 (baseline) + 1500 (size 300) + 4000 (size 800) + 1500 (k=3) + 5000 (k=10) + 2500 (BM25) + 2500 (hybrid) + 2500 (rerank) = 22,000; plus 8 × 300 overhead = 24,400 per question ⇒ ≈ 1.46 M generation input tokens; the judge sees roughly the same context plus the answer ⇒ ≈ 1.5 M more. **≈ 3 M input tokens plus ≈ 0.3 M output tokens for the whole suite**, before re-runs. Multiply by the provider's current per-token prices *(verify)*; free tiers may cap this, in which case run suites across days using the cache and resumable runs. Retrieval-only grid runs cost no LLM tokens.

## 4. Security Constraints

| ID | Constraint |
|---|---|
| C-SEC-1 | API keys only in environment/`.env`; never committed, logged, or written to run artefacts. |
| C-SEC-2 | Document text and user questions are transmitted to a third-party LLM provider; do not index confidential or personal data unless provider terms and your obligations allow it. |
| C-SEC-3 | Streamlit app has no authentication; run on localhost; a public deployment must disable uploads or add access control. |
| C-SEC-4 | Uploaded files are untrusted: extension allow-list, size cap, sanitised storage names, no execution. |
| C-SEC-5 | Retrieved text is untrusted input to the LLM (prompt-injection risk); the LLM has no tools. |
| C-SEC-6 | Logs avoid storing full prompts/documents at INFO level. |

## 5. Legal: Copyright and Licensing

- **Corpus:** use documents you may legally copy and redistribute (e.g., public-domain works, government publications where permitted, Creative Commons / open-licence documentation or papers). Record source URL and licence per document in `MANIFEST.csv`. Do not commit documents whose licence forbids redistribution; instead commit the manifest and a download script/instructions, and keep `data/raw_documents/` git-ignored by default.
- **Generated outputs:** answers quote or paraphrase licensed text; keep excerpts short in README/screenshots.
- **Code licence:** MIT or Apache-2.0 suggested for the project's own code. **PyMuPDF is licensed AGPL-3.0 (with a commercial option)**: using it in an open-source repository is straightforward, but distributing a network service built on it carries AGPL obligations. The `Loader` interface allows replacing it with a permissively licensed library (e.g., `pypdf`) if that becomes a concern. Verify licences of all dependencies and models (the embedding model and any cross-encoder) before release.
- **LLM provider terms:** check data-use and retention terms of the chosen API tier, especially for free tiers *(verify)*.

## 6. Assumptions

| ID | Assumption | How to validate | If false |
|---|---|---|---|
| A-1 | A 20–30 document corpus with permissive licences can be assembled on one topic | Phase 1 | Use fewer docs temporarily; document in manifest; broaden topic |
| A-2 | Documents are English and text-extractable | Spot-check | Drop/replace documents |
| A-3 | The author can write ≥ 50 questions with verbatim evidence and ≥ 15 % unanswerable | Phase 5 | Extend schedule; reduce to 50 minimum |
| A-4 | LLM API quota suffices for ~10³ calls, plus development calls | Check limits before Phase 4 | Use caching, `dev` split, smaller runs, or an alternate provider |
| A-5 | Gemini (or the chosen provider) supports reliable JSON output | Phase 4 smoke tests | Tolerant parser + repair; switch provider via abstraction |
| A-6 | CPU embedding is fast enough (≤ 15 min for the corpus) | Phase 3 | Smaller batch/chunk count; cache embeddings per collection |
| A-7 | The same LLM can serve as judge acceptably | Calibration | Use a different model/provider for judging, or two-call judge |
| A-8 | Hit-Rate denominators exclude unanswerable questions | Documented in FLOW §4 | — |
| A-9 | The brief's "300/500/800 tokens" are measured with the embedder's tokenizer | DEC-006 | Switch counter; re-run Exp 1 |

## 7. Risks (project-level) and Mitigations

| Risk | Likelihood | Impact | Mitigation | Detailed entry |
|---|---|---|---|---|
| Embedder truncation confounds Exp 1 | High | High | Flag/report truncation; max_seq_length 512; optional longer-context embedder | RISK-CHK-02 |
| API quota/cost blocks experiments | Medium | High | Cache, resumable runs, `dev` split first, cost guard, retrieval-only grid | RISK-GEN-05, RISK-EVAL-07 |
| Judge unreliable | Medium | High | Calibration, separate model, two-call fallback, caveats | RISK-EVAL-01 |
| Noisy small dataset | High | Medium | CIs, paired comparisons, counts | RISK-EVAL-03 |
| Corpus quality (bad PDF text) | Medium | High | Inspect extracted text per document in Phase 1 | RISK-ING-03 |
| Dataset authoring takes longer than planned | High | Medium | Start pilot questions in Phase 1; minimum viable 50 | A-3 |
| Scope creep (reranking, RAGAS, deployment) | Medium | Medium | MVP/Advanced split in PRD; advanced items only after Phase 6 core completes | PRD §12 |
| Licence/AGPL issues | Low | Medium | Manifest; loader abstraction | RISK-DEP-03 |
| Leakage of parametric knowledge | Medium | Medium | Less-famous documents; closed-book baseline | RISK-EVAL-04 |
| Secrets committed | Low | Critical | `.gitignore`, secret scan, `.env.example` | RISK-DEP-02 |

## 8. Explicit Non-Goals Caused by Constraints

No OCR, no GPU training, no large-scale benchmarking, no claims of statistical significance without the supporting analysis, no production SLA.
