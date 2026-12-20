# DECISION.md — Architecture and Technical Decision Log

ADR-style log. **Status values:** `Accepted` (reasonably settled), `Provisional` (needs validation by a named experiment/check), `Superseded`.
Related: [PRD](PRD.md) · [ARCHITECTURE](ARCHITECTURE.md) · [TECH_STACK](TECH_STACK.md) · [CONSTRAINTS](CONSTRAINTS.md)

| ID | Decision | Status |
|---|---|---|
| DEC-001 | Python 3.11 as the single implementation language | Accepted |
| DEC-002 | Streamlit for the UI | Accepted |
| DEC-003 | ChromaDB (persistent, local) as vector store | Accepted |
| DEC-004 | `all-MiniLM-L6-v2` as initial embedder; handle its sequence limit explicitly | **Provisional** |
| DEC-005 | `LLMClient` abstraction; Gemini as first provider | **Provisional** |
| DEC-006 | Token-aware recursive chunking, page-bounded, own implementation | **Provisional** |
| DEC-007 | Dense retrieval: cosine over normalised embeddings | Accepted |
| DEC-008 | BM25 via `rank_bm25`, in-memory, rebuilt from the vector store | Accepted |
| DEC-009 | Hybrid = Reciprocal Rank Fusion | **Provisional** |
| DEC-010 | Optional cross-encoder reranker | **Provisional** |
| DEC-011 | RAGAS only as an optional cross-check | **Provisional** |
| DEC-012 | Custom LLM-as-judge for faithfulness (primary) | **Provisional** |
| DEC-013 | Evaluation dataset: versioned JSON with evidence spans, not chunk IDs | Accepted |
| DEC-014 | Persistence: Chroma + SQLite + files on local disk | Accepted |
| DEC-015 | Deployment: local-first; hosted demo optional | **Provisional** |
| DEC-016 | Cache and pin LLM calls for reproducibility | Accepted |
| DEC-017 | No LangChain/LlamaIndex | Accepted |
| DEC-018 | Configuration: `.env` + TOML + frozen dataclasses | Accepted |

---

## DEC-001 — Python 3.11
- **Context:** ML ecosystem (sentence-transformers, RAGAS, Chroma, Streamlit) is Python-first.
- **Alternatives:** TypeScript (good UI, weak eval/ML tooling); Python 3.12 (newer, occasionally missing wheels); 3.10 (older, still supported).
- **Chosen:** Python 3.11 (3.10–3.12 expected to work; CI/README pin 3.11).
- **Reasoning:** mature wheels for PyTorch and scientific stack; `tomllib` in stdlib (used for configs); good typing features.
- **Advantages:** one language end to end; stdlib `sqlite3`, `tomllib`, `dataclasses`, `logging`.
- **Disadvantages:** slower than compiled languages (irrelevant at ≤10⁴ chunks); dependency size.
- **Consequences:** all docs/commands assume 3.11; wheel availability must be rechecked when upgrading.

## DEC-002 — Streamlit
- **Context:** Need a chat page and a dashboard with tables/charts, built fast, clean look.
- **Alternatives:** Gradio (good for demos, weaker dashboards); FastAPI + React (more work, outside the project's focus); Dash/Panel.
- **Chosen:** Streamlit, multipage via `st.navigation` with `app/main.py` entrypoint (an addition to the suggested structure).
- **Reasoning:** Python-only, native chat elements, Plotly/Pandas integration, quick iteration.
- **Advantages:** minimal code; easy deploy to Streamlit Community Cloud/Spaces.
- **Disadvantages:** script-rerun model complicates state; no built-in auth; weak concurrency story.
- **Consequences:** heavy objects (embedder, Chroma client, BM25 index) must live in `st.cache_resource`; all logic stays in `src/` so the UI is a thin layer and could be replaced by a FastAPI layer later (API boundary defined in ARCHITECTURE §12).

## DEC-003 — ChromaDB
- **Context:** Need local persistent vector storage with metadata, ≤ ~10⁴ chunks.
- **Alternatives:** FAISS (fast, no metadata/persistence layer, more glue); Qdrant (excellent, usually run as a server/container); pgvector (needs Postgres); LanceDB; plain NumPy matrix + SQLite (zero-dependency, very transparent).
- **Chosen:** ChromaDB `PersistentClient`, cosine space, one collection per (embedder, chunk config).
- **Reasoning:** specified in the brief; embedded mode; stores documents + metadata + vectors in one place.
- **Advantages:** simple API; metadata filters; persistence.
- **Disadvantages:** metadata values must be scalar and non-null; API and storage format have changed between versions; single-process-friendly (concurrent writers are a risk); BM25 not built in.
- **Consequences:** pin the version; wrap Chroma behind a `VectorStore` interface so FAISS/Qdrant/NumPy can be swapped; use sentinel `-1` for missing page numbers; the UI and CLI must not write concurrently (RISK-DB-002).

## DEC-004 — Embedding model: `sentence-transformers/all-MiniLM-L6-v2` (Provisional)
- **Context:** Brief mandates this as the initial model. Per its model card the default `max_seq_length` is 256 word-pieces and inputs beyond it are silently truncated; it was trained on short passages. The position-embedding limit is 512.
- **Problem:** Experiment 1 uses chunks of 300/500/800 tokens. With the default limit, chunks ≥ 300 tokens are partly invisible to the dense retriever, and 800-token chunks exceed even the 512 hard limit. Dense results would then reflect truncation rather than chunk size, **confounding Exp 1**. BM25 and the LLM see the full chunk.
- **Alternatives:**
  1. Use as-is, ignore truncation (hidden confound — rejected).
  2. Set `max_seq_length=512` and flag chunks that still exceed it.
  3. Keep the model, make the confound **explicit and measured**: record `token_count` and `truncated_by_embedder` per chunk; report the truncated fraction per chunk size; interpret Exp 1 dense results accordingly.
  4. Additionally run Exp 1 with a longer-context embedder (e.g., a 512-token model such as BGE-small or similar) as a labelled side-experiment.
- **Chosen:** Option 2 + 3 (set limit to 512; flag and report truncation); option 4 deferred as an *advanced* experiment if Exp 1 shows truncation effects.
- **Reasoning:** keeps the mandated model, avoids silent invalid conclusions, costs nothing.
- **Advantages:** small (≈ 80 MB class), fast on CPU, 384-dim vectors.
- **Disadvantages:** weaker than newer embedders; English-centric; short effective context.
- **Consequences:** results for chunk size 800 must be reported with the truncated fraction; `Embedder` interface exposes `max_tokens` and `model_id`; collections encode the model slug. **Validate:** compute truncated fractions after first ingestion; confirm limits from the installed model's config, not from this document.

## DEC-005 — LLM provider abstraction; Gemini first (Provisional)
- **Context:** Brief requires an API LLM behind a swappable abstraction. The author already works with the Gemini API.
- **Alternatives:** OpenAI, Anthropic, local models via Ollama/llama.cpp, an aggregator such as LiteLLM.
- **Chosen:** `LLMClient` `Protocol` with `generate(request) -> LLMResponse`; first implementation `GeminiClient` (official SDK). Model name is env-configurable (`LLM_MODEL`) and **not hard-coded**. Generator and judge are separately configurable.
- **Reasoning:** familiarity lowers risk; the abstraction keeps the pipeline provider-agnostic; LiteLLM would add a dependency for a feature we can implement in ~50 lines per provider.
- **Advantages:** small interface; testable with a `FakeLLMClient`.
- **Disadvantages:** one concrete provider initially; JSON-mode and usage-metadata semantics differ per provider, so the interface normalises them (`text`, `prompt_tokens`, `completion_tokens`, `latency_s`).
- **Consequences:** verify current quotas, pricing, model names and structured-output support at implementation time (CONSTRAINTS C-LLM). Provider JSON-mode is requested, but responses are still validated with Pydantic.

## DEC-006 — Chunking strategy (Provisional)
- **Context:** Chunking is experiment variable #1; implementation must be transparent and measurable.
- **Alternatives:** fixed-size character windows; sentence-based; recursive (paragraph → sentence → word); semantic chunking (embedding-based); structure-aware (Markdown headings); LangChain splitters.
- **Chosen:** own recursive splitter: split by paragraph, then sentence, then token window; pack greedily up to `chunk_size` tokens counted with the **embedder's tokenizer**; overlap in tokens (experiments use 10 % of size); chunks **never cross page boundaries**; Markdown heading path stored as `section` metadata.
- **Reasoning:** token counting with the embedder's tokenizer makes "300/500/800 tokens" precise and makes truncation detectable; page-bounded chunks guarantee correct page citations.
- **Advantages:** deterministic; no dependency; easy unit testing (property tests).
- **Disadvantages:** page-bounded chunking loses cross-page context and produces short tail chunks; sentence splitting by regex is imperfect.
- **Consequences:** `char_start/char_end` offsets stored for evidence matching; `chunk_id = {doc_id}:{page}:{chunk_index}`. **Validate:** compare page-bounded vs. unbounded on the pilot set if time permits.

## DEC-007 — Dense retrieval
- **Chosen:** embed query with the same model; normalised vectors; cosine similarity via Chroma (`hnsw:space = cosine`; distance = 1 − similarity). No query prefix (MiniLM does not use one).
- **Alternatives:** inner product (equivalent when normalised); exact brute-force NumPy search (viable at this scale, useful as a correctness oracle in tests).
- **Advantages:** semantic matching. **Disadvantages:** weak on exact identifiers, rare terms, numbers. **Consequences:** a brute-force NumPy search is used in tests to validate Chroma results at small scale.

## DEC-008 — BM25
- **Alternatives:** `rank_bm25`; `bm25s` (faster); Whoosh/Tantivy/Elasticsearch/OpenSearch (overkill); SQLite FTS5 (no extra dependency, built-in bm25 function).
- **Chosen:** `rank_bm25.BM25Okapi`, in-memory, built from chunk texts pulled from the Chroma collection (single source of truth); simple tokenisation (lowercase, alphanumeric split, optional stopword removal, **no stemming** in v1).
- **Reasoning:** minimal and readable; corpus is small.
- **Disadvantages:** rebuilt at startup and after index changes; `rank_bm25` is lightly maintained. **Consequences:** index invalidation hooks on delete/re-index (RISK-RET-005); the `KeywordRetriever` interface permits swapping to SQLite FTS5 or `bm25s`.

## DEC-009 — Hybrid retrieval via RRF (Provisional)
- **Alternatives:** weighted sum of normalised scores (needs score calibration; scales differ); learned fusion (out of scope); RRF.
- **Chosen:** Reciprocal Rank Fusion, `score(d) = Σ 1/(rrf_k + rank_i(d))`, `rrf_k = 60`, candidate pool of 30 from each retriever.
- **Reasoning:** rank-based ⇒ no score normalisation; widely used; one hyperparameter.
- **Disadvantages:** ignores score magnitude; ties; `rrf_k` and pool size are untuned. **Consequences:** `rrf_k` and `candidate_pool` live in config and are stored with each run. **Validate:** optional sensitivity check (`rrf_k` ∈ {20, 60, 100}) if budget allows; weighted-score fusion is the documented fallback.

## DEC-010 — Reranking (Provisional, Advanced)
- **Chosen:** optional `CrossEncoderReranker` (a MiniLM-class cross-encoder from sentence-transformers) applied to the top-30 hybrid candidates, returning top-k. Exact model chosen at implementation time.
- **Alternatives:** LLM-based reranking (costly); Cohere/other rerank APIs (extra provider); none.
- **Disadvantages:** extra model download and latency; cross-encoders also have sequence limits (same truncation concern). **Consequences:** Exp 4 reports latency delta next to quality delta.

## DEC-011 — RAGAS (Provisional: optional cross-check only)
- **Context:** Brief allows "RAGAS or a well-defined LLM-as-a-Judge".
- **Alternatives:** RAGAS as primary; custom judge as primary; both.
- **Chosen:** custom judge is primary (DEC-012); RAGAS faithfulness is run on a **subset** (e.g., the baseline run) as a cross-check and to report agreement between the two.
- **Reasoning:** RAGAS' API has changed across releases; it multiplies LLM calls per query, binds to specific LLM/embedding wrappers, and is harder to cache and debug. Using it as a cross-check still adds the credibility of a widely known tool.
- **Disadvantages:** two faithfulness numbers to explain. **Consequences:** `ragas` is an *optional* dependency (`requirements-optional.txt`); the code path is isolated in `src/evaluation/ragas_adapter.py`.

## DEC-012 — Custom LLM-as-a-Judge for faithfulness (Provisional)
- **Method:** one structured call receives question, retrieved context (labelled blocks), and generated answer; the judge (a) lists atomic factual claims in the answer, (b) labels each `supported` / `unsupported` / `contradicted` strictly relative to the context (not world knowledge), (c) returns JSON. Score = supported ÷ total claims. Abstention answers are excluded from faithfulness and scored by abstention accuracy. Temperature 0; judge model configurable and preferably different from the generator.
- **Alternatives:** two-call decomposition/verification (more reliable, ~2× cost); NLI model (cheap, local, weaker on long context); human annotation (gold, not scalable).
- **Reasoning:** one call keeps budget manageable; calibration against ≥ 20 human labels quantifies reliability.
- **Disadvantages / limitations (to be reproduced in README):** judge errors and non-determinism; self-preference bias if the same model family generates and judges; sensitivity to prompt wording; verbosity bias; faithfulness ≠ correctness (a faithful answer to irrelevant context scores high); claim granularity varies; long contexts degrade judging.
- **Consequences:** prompt is versioned (`judge-v1`) and part of the cache key; calibration set stored in `data/evaluation/judge_calibration.json`; if raw agreement is poor, switch to the two-call variant before running experiments.

## DEC-013 — Evaluation dataset format
- **Chosen:** single JSON file per version: `data/evaluation/dataset_v<semver>.json`, Pydantic-validated. Ground truth is expressed as **evidence spans** (`doc_id`, `page`, verbatim `quote`) rather than chunk IDs, because chunk IDs change with chunk size. Chunk-level relevance is derived at evaluation time by character-offset overlap (≥ 50 % of span covered, configurable). Fields also include `category`, `answerable`, `expected_answer`, `split` (`dev`/`test`).
- **Alternatives:** chunk-ID labels (breaks under chunk experiments); CSV (poor for nested evidence); JSONL (fine; JSON preferred for human review and diffs); HF datasets.
- **Advantages:** config-independent ground truth; human-readable; validated.
- **Disadvantages:** quotes may fail to resolve after extraction changes ⇒ validator and corpus hash. **Consequences:** `dev` split for prompt/judge development; `test` split for reported numbers; dataset frozen before Phase 6.

## DEC-014 — Data persistence
- **Chosen:** `vectorstore/chroma/` (vectors + chunk text + metadata); `vectorstore/registry.sqlite` (documents: `doc_id`, filename, sha256, pages, status, ingested_at); `data/processed_documents/<doc_id>.json` (extracted per-page text, enabling re-index without re-parsing); `data/raw_documents/` (original files); `.cache/llm_cache.sqlite`; `experiments/results/<run_id>/` (immutable run artefacts).
- **Alternatives:** everything in Chroma; Postgres; JSON-only.
- **Disadvantages:** several stores must stay consistent ⇒ ingestion is transactional per document (registry row written last; rollback deletes partial chunks). **Consequences:** `vectorstore/`, `.cache/`, and raw documents are git-ignored; dataset, configs, and run summaries are committed.

## DEC-015 — Deployment (Provisional)
- **Chosen:** local-first (`streamlit run app/main.py`). Optional Dockerfile and optional hosted demo (Streamlit Community Cloud or Hugging Face Spaces).
- **Concerns:** ephemeral filesystems ⇒ vector store must be rebuilt on start or the demo ships a small pre-built corpus; PyTorch memory footprint may exceed free-tier limits; API key must be a platform secret; no authentication ⇒ a public demo must disable uploads or enforce limits.
- **Consequences:** the hosted demo is explicitly optional and is not a success criterion. Decision to be revisited after measuring RAM use in Phase 8.

## DEC-016 — LLM call cache and reproducibility
- **Chosen:** SQLite cache keyed by SHA-256 of (provider, model, temperature, max tokens, prompt version, full rendered prompt). Temperature 0 for generation and judging. Cache hits return stored text and stored token counts, flagged `cached=true`.
- **Reasoning:** hosted LLMs are not strictly deterministic even at temperature 0; caching makes re-runs identical and cheap, and makes dashboards reproducible.
- **Disadvantages:** stale cache if prompts change without a version bump (the *rendered prompt* is in the key, so edits invalidate automatically); cache cannot hide that a fresh run may differ. **Consequences:** run metadata records cache hit rate; a `--no-cache` flag exists for variance studies.

## DEC-017 — No LangChain / LlamaIndex
- **Reasoning:** the project's value is understanding and measuring each stage; every framework abstraction would hide chunking, fusion, prompting and citation logic that we need to instrument. The needed functionality (loaders, splitter, retriever interface, prompt formatting) is ~500 lines of direct Python.
- **Disadvantages:** reinventing small utilities; less "ecosystem" familiarity. **Consequences:** if a reviewer asks for a LangChain comparison, it can be added as an *adapter* implementing `Retriever`, not as a core dependency.

## DEC-018 — Configuration
- **Chosen:** secrets and environment-specific values in `.env` (loaded with `python-dotenv`); experiment parameters in TOML (stdlib `tomllib`); typed frozen `dataclasses` (`Settings`, `PipelineConfig`, `ExperimentConfig`) validated at startup. `config_hash` = SHA-256 of canonical JSON of `PipelineConfig`, stored with every run and collection.
- **Alternatives:** YAML (extra dependency), Pydantic-Settings, Hydra (overkill).
- **Consequences:** `.env.example` documents every variable; no key appears in code, logs, or run artefacts.
