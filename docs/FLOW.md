# FLOW.md — Application and System Flow

Related: [ARCHITECTURE](ARCHITECTURE.md) · [DECISION](DECISION.md) · [PRD](PRD.md)

Conventions: `snake_case` names refer to Python modules/functions proposed in ARCHITECTURE.md. Data shapes (`Page`, `Chunk`, `RetrievedChunk`, `Answer`) are defined in ARCHITECTURE §9.

---

## 1. Overall System Flow

```mermaid
flowchart LR
    subgraph UI["Streamlit app"]
        C["Chat page"]
        D["Dashboard page"]
    end
    CLI["CLI: python -m src.cli"]

    subgraph CORE["src/ (core library)"]
        ING["Ingestion service"]
        PIPE["RAGPipeline"]
        EVAL["Evaluation runner"]
        EXP["Experiment runner"]
    end

    subgraph STORE["Local storage"]
        RAW[("data/raw_documents")]
        PROC[("data/processed_documents")]
        CH[("ChromaDB vectorstore/chroma")]
        REG[("registry.sqlite")]
        CACHE[("LLM cache .cache/")]
        RES[("experiments/results")]
        DS[("data/evaluation dataset")]
    end

    LLM(["LLM API (generator + judge)"])

    C --> ING
    C --> PIPE
    CLI --> ING
    CLI --> PIPE
    CLI --> EVAL
    CLI --> EXP
    ING --> RAW
    ING --> PROC
    ING --> CH
    ING --> REG
    PIPE --> CH
    PIPE --> LLM
    PIPE --> CACHE
    EVAL --> PIPE
    EVAL --> DS
    EVAL --> LLM
    EXP --> EVAL
    EVAL --> RES
    EXP --> RES
    D --> RES
```

---

## 2. Document Upload, Extraction, Chunking, Embedding and Storage

### 2.1 Step table

| # | Step | Component | Input → Output | Failure handling |
|---|---|---|---|---|
| 1 | Receive file (UI upload or CLI path) | `app/chatbot.py` / `cli.py` | bytes + filename | size > `MAX_UPLOAD_MB` ⇒ `FileTooLargeError` |
| 2 | Validate extension and sniff type | `ingestion.loaders.detect_type` | filename, first bytes → `pdf`/`txt`/`md` | other ⇒ `UnsupportedFormatError` |
| 3 | Compute `doc_id` = SHA-256[:12] | `utils.hashing` | bytes → `doc_id` | — |
| 4 | Duplicate check | `DocumentRegistry.exists(doc_id)` | `doc_id` → bool | exists ⇒ return `IngestResult(status="duplicate")`, stop |
| 5 | Save original under `data/raw_documents/<doc_id>_<safe_name>` | `IngestionService` | bytes → path | disk error ⇒ `IngestionError` |
| 6 | Extract text | `PdfLoader` (PyMuPDF per page) / `TextLoader` / `MarkdownLoader` | path → `list[Page]` (`page` 1-based or `None`) | encrypted/corrupt ⇒ `CorruptDocumentError`; no text on any page ⇒ `EmptyDocumentError` |
| 7 | Normalise text | `utils.text.normalize` | page text → cleaned text (unicode NFKC, de-hyphenate line breaks, collapse whitespace, drop null chars); **offsets map is kept** | — |
| 8 | Persist extracted pages | `IngestionService` | `list[Page]` → `data/processed_documents/<doc_id>.json` | — |
| 9 | Chunk | `Chunker.split(pages, config)` | pages → `list[Chunk]` with `chunk_id`, offsets, `token_count` | zero chunks ⇒ `EmptyDocumentError` |
| 10 | Embed | `Embedder.embed_documents(texts)` | texts → `ndarray[n, d]` (L2-normalised); batch size from config | OOM ⇒ halve batch and retry once |
| 11 | Flag truncation | `Embedder.token_len` | token_count > `max_tokens` ⇒ `truncated_by_embedder=True` | — |
| 12 | Upsert into Chroma collection `chunks_<model>_cs<size>_ov<overlap>` | `ChromaStore.add` | ids, embeddings, documents, metadatas | exception ⇒ delete any ids added for this `doc_id`, re-raise as `VectorStoreError` |
| 13 | Register document | `DocumentRegistry.add` (**last**) | `doc_id`, filename, sha256, pages, chunk counts | — |
| 14 | Invalidate BM25 index for that collection | `BM25Retriever.invalidate()` | — | — |

Ordering note: the registry row is written last, so a crash before step 13 leaves the document "not registered"; a startup consistency check deletes orphan chunks whose `doc_id` is absent from the registry.

### 2.2 Ingestion diagram

```mermaid
flowchart TD
    A["Upload / CLI path"] --> B{"Allowed type and size?"}
    B -- no --> E1["UnsupportedFormatError / FileTooLargeError - report, continue batch"]
    B -- yes --> C["Compute doc_id from SHA-256"]
    C --> D{"doc_id in registry?"}
    D -- yes --> E2["Return duplicate - no changes"]
    D -- no --> F["Save raw file"]
    F --> G["Extract pages (PyMuPDF / text / markdown)"]
    G --> H{"Any text?"}
    H -- no --> E3["EmptyDocumentError - remove raw file, report"]
    H -- yes --> I["Normalise text and keep offset map"]
    I --> J["Save processed pages JSON"]
    J --> K["Chunk per page: size, overlap, token-aware"]
    K --> L["Embed chunks in batches"]
    L --> M["Flag truncated_by_embedder"]
    M --> N["Upsert to Chroma collection"]
    N --> O{"Upsert ok?"}
    O -- no --> E4["Rollback chunks of doc_id - VectorStoreError"]
    O -- yes --> P["Write registry row"]
    P --> Q["Invalidate BM25 index"]
    Q --> R["IngestResult: ok, n_pages, n_chunks"]
```

### 2.3 Deletion and re-indexing flows

**Delete** (`delete_document(doc_id)`): for every collection in the registry → `ChromaStore.delete(where={"doc_id": doc_id})` → delete processed JSON and raw file → delete registry row → invalidate BM25 indexes. Verify `count(where doc_id)==0` in each collection; mismatch ⇒ logged `ERROR` and surfaced.

**Re-index** (`reindex(chunk_config)`): for every registered doc → load `processed_documents/<doc_id>.json` → chunk with new config → embed → write to the collection named for the new config (existing collections untouched unless `--replace`). No re-parsing of PDFs.

---

## 3. User Query Flow (RAG Query Pipeline)

### 3.1 Step table

| # | Step | Component | Data passed |
|---|---|---|---|
| 1 | Receive question + `RetrievalConfig` (strategy, k, chunk config) | UI / CLI / evaluation runner | `question: str`, `config` |
| 2 | Validate (non-empty, length ≤ 2,000 chars) | `RAGPipeline.answer` | — |
| 3 | Select retriever by name | `retrieval.factory.build(config)` | `Retriever` instance |
| 4 | **Dense**: embed query → Chroma `query(n_results=pool)` | `DenseRetriever` | query vector → ranked `(chunk, cosine_sim)` |
| 5 | **BM25**: tokenise query → scores over all chunks → top `pool` | `BM25Retriever` | tokens → ranked `(chunk, bm25_score)` |
| 6 | **Hybrid**: run 4 and 5 with pool = 30; fuse by RRF; keep top `k` (or top 30 if a reranker follows) | `HybridRetriever` | two rank lists → fused list with `rrf_score` and per-source ranks |
| 7 | *(optional)* **Rerank** top-30 with cross-encoder, keep top `k` | `CrossEncoderReranker` | `(query, chunk.text)` pairs → relevance scores |
| 8 | Truncate to `top_k` and attach rank/score metadata | `Retriever` | `list[RetrievedChunk]` |
| 9 | Build prompt: instructions + labelled context `[S1]…[Sk]` + question; record `label → chunk_id` map | `generation.prompts.build_rag_prompt` | `PromptBundle(prompt, label_map)` |
| 10 | Context-size guard: if estimated prompt tokens > model limit, drop lowest-ranked chunks and log a warning | `Generator` | — |
| 11 | Check LLM cache → else call provider with timeout and retry policy | `LLMClient` | `LLMRequest` → `LLMResponse(text, tokens, latency)` |
| 12 | Parse JSON → `{answer, sufficient_context, citations}` ; on failure one repair retry | `generation.generator` | `ParsedAnswer` |
| 13 | Resolve citations: `S#` → `chunk_id` → filename/page; drop labels not in `label_map` (flag `invalid_citations`) | `generation.citations` | `list[Citation]` |
| 14 | Assemble `Answer` (text, citations, retrieved chunks, `abstained`, timings, tokens, config hash) and return | `RAGPipeline` | `Answer` |

### 3.2 Query diagram

```mermaid
sequenceDiagram
    autonumber
    actor U as User / Eval runner
    participant P as RAGPipeline
    participant R as Retriever (dense / bm25 / hybrid)
    participant E as Embedder
    participant V as ChromaStore
    participant B as BM25 index
    participant X as Reranker (optional)
    participant G as Generator
    participant L as LLMClient
    participant K as LLM cache

    U->>P: answer(question, config)
    P->>R: retrieve(question, k)
    alt dense or hybrid
        R->>E: embed_query(question)
        E-->>R: query vector
        R->>V: query(vector, n=pool)
        V-->>R: chunks + distances
    end
    alt bm25 or hybrid
        R->>B: top_n(tokens, n=pool)
        B-->>R: chunks + bm25 scores
    end
    opt hybrid
        R->>R: fuse ranks with RRF
    end
    opt reranking enabled
        R->>X: rerank(question, candidates)
        X-->>R: reordered candidates
    end
    R-->>P: list of RetrievedChunk (top k)
    P->>G: generate(question, chunks)
    G->>G: build prompt, label map S1..Sk
    G->>K: lookup(hash)
    alt cache hit
        K-->>G: stored response
    else cache miss
        G->>L: complete(request)
        L-->>G: text, tokens, latency
        G->>K: store
    end
    G->>G: parse JSON, resolve citations
    G-->>P: Answer
    P-->>U: Answer with citations, chunks, timings
```

### 3.3 Hybrid retrieval detail

1. Dense list `D` = top 30 by cosine; BM25 list `B` = top 30 by BM25.
2. For each chunk in `D ∪ B`: `rrf = Σ_{L∈{D,B}, c∈L} 1 / (60 + rank_L(c))` (rank starts at 1; absent from a list ⇒ no contribution).
3. Sort by `rrf` desc; tie-break by best individual rank, then `chunk_id` (deterministic).
4. Output keeps `dense_rank`, `bm25_rank`, `dense_score`, `bm25_score`, `rrf_score` for UI/debugging.

### 3.4 Abstention flow

The model sets `sufficient_context=false` and the answer text becomes a fixed message ("The indexed documents do not contain enough information to answer this question."). The pipeline sets `Answer.abstained=True`, still returns retrieved chunks (so the user can inspect what was found), and returns an empty citation list. Faithfulness is not scored for abstentions.

---

## 4. Evaluation Flow

### 4.1 Step table

| # | Step | Component | Data |
|---|---|---|---|
| 1 | Load run config (TOML) → `PipelineConfig`; compute `config_hash`; create `run_id` | `evaluation.runner` | config |
| 2 | Load + validate dataset; verify corpus hash matches dataset header (warn/fail on mismatch) | `evaluation.dataset` | `EvalDataset` |
| 3 | Ensure collection for the chunk config exists (build from processed text if not) | `ingestion` | collection |
| 4 | Resolve evidence quotes → character spans in processed pages (normalised matching); unresolved ⇒ `DatasetError` listing question IDs | `evaluation.evidence` | `ResolvedEvidence` |
| 5 | For each question (optionally filtered by `split`): retrieve top-10 once | `Retriever` | ranking (≤ 10 `RetrievedChunk`) |
| 6 | **Retrieval metrics**: for k ∈ {3,5,10}, doc-level and chunk-level hit from the *same* ranking; also span-recall@k | `retrieval_metrics` | per-query booleans |
| 7 | Generate answer with the run's `top_k` (first `k` of the ranking, so retrieval and generation are consistent) | `RAGPipeline` | `Answer` (errors captured) |
| 8 | **Abstention**: compare `abstained` with `answerable` | `abstention` | per-query label |
| 9 | **Faithfulness** (answered, non-abstained, non-error): judge call with question + *the chunks shown to the generator* + answer → claims & verdicts | `faithfulness` | score, claim table |
| 10 | Write per-query record immediately (append-only JSONL) so a crash loses at most one query | `runner` | `results/<run_id>/queries.jsonl` |
| 11 | Aggregate: means, counts, exclusions, latency percentiles, token totals, cache-hit rate; optional bootstrap CIs | `stats` | `summary.json` |
| 12 | Write metadata: git commit, dataset version/hash, prompt versions, model IDs, library versions, timings | `runner` | `metadata.json`, `config.json` |

```mermaid
flowchart TD
    A["Load run config and compute config_hash"] --> B["Load and validate dataset"]
    B --> C["Resolve evidence quotes to character spans"]
    C --> D{"All answerable questions resolved?"}
    D -- no --> X["Abort with list of failing question IDs"]
    D -- yes --> E["Ensure vector collection for chunk config"]
    E --> F["For each question"]
    F --> G["Retrieve top-10 ranking"]
    G --> H["Compute doc-level and chunk-level hits at k=3,5,10"]
    H --> I["Generate answer using top_k chunks"]
    I --> J{"Generation error?"}
    J -- yes --> K["Record error, exclude from answer metrics"]
    J -- no --> L{"Abstained?"}
    L -- yes --> M["Record abstention outcome"]
    L -- no --> N["LLM judge: claims vs context"]
    N --> O["Record faithfulness"]
    K --> P["Append record to queries.jsonl"]
    M --> P
    O --> P
    P --> Q{"More questions?"}
    Q -- yes --> F
    Q -- no --> R["Aggregate metrics and exclusions"]
    R --> S["Write summary.json, metadata.json"]
```

**Metric definitions.**
- *Doc-level Hit@k* = (# answerable queries with ≥ 1 top-k chunk from an expected document) ÷ (# answerable queries) × 100.
- *Chunk-level Hit@k* = (# answerable queries with ≥ 1 top-k chunk covering ≥ `min_evidence_coverage` of any evidence span) ÷ (# answerable queries) × 100.
- Unanswerable questions have no evidence and are excluded from Hit-Rate denominators (reported separately via abstention accuracy). This clarifies the "total evaluation queries" in the project brief: the denominator is *answerable* queries.
- *Faithfulness* = mean over answered queries of (supported claims ÷ total claims); answers with zero extractable claims are counted separately.

---

## 5. Experiment Execution and Comparison Flow

Experiments are **one-factor-at-a-time (OFAT) from a baseline** for generation runs, plus a **retrieval-only factorial grid** that is cheap because it needs no LLM calls and gets k-sweeps for free from one top-10 ranking.

Baseline (provisional): chunk 500 / overlap 50, dense, k = 5, no reranker.

| Experiment | Varies | Fixed | Generation runs | Retrieval-only runs |
|---|---|---|---|---|
| Exp 1 | chunk ∈ {300, 500, 800} | dense, k=5 | 3 (baseline shared) | 3 |
| Exp 2 | k ∈ {3, 5, 10} | chunk 500, dense | 3 (baseline shared) | (from ranking) |
| Exp 3 | strategy ∈ {dense, bm25, hybrid} | chunk 500, k=5 | 3 (baseline shared) | 3 |
| Exp 4 (adv.) | reranker ∈ {off, on} | chunk 500, hybrid, k=5 | 1 new (hybrid-off shared with Exp 3) | 1 |
| **Total distinct generation configs** | | | **8** | 3 chunk × 3 strategy (+3 reranked) grid |

```mermaid
flowchart TD
    A["Experiment TOML config"] --> B["Expand into list of RunConfigs"]
    B --> C["Deduplicate by config_hash"]
    C --> D{"Result already stored for hash + dataset + prompt version?"}
    D -- yes --> E["Reuse stored run"]
    D -- no --> F["Ensure collection for chunk config"]
    F --> G["Execute evaluation flow"]
    G --> H["Write immutable run directory"]
    E --> I["Collect runs"]
    H --> I
    I --> J["report: load summary.json of all runs in experiment"]
    J --> K["Build comparison tables (CSV)"]
    K --> L["Build charts: Hit-Rate by config, faithfulness by config, latency vs quality"]
    L --> M["Optional: bootstrap CIs and paired differences vs baseline"]
    M --> N["Write experiments/results/reports/experiment_name/"]
    N --> O["Dashboard reads reports and runs"]
```

---

## 6. Reranking Flow (Advanced)

Hybrid returns top-30 → cross-encoder scores each `(question, chunk.text)` → sort by score → take top-k. Record `rerank_score`, original rank, and latency separately so the dashboard can show rank movement. Inputs beyond the cross-encoder's max length are truncated (flagged in metadata).

---

## 7. Citation Generation Flow

1. Prompt labels contexts `[S1]…[Sk]`; model must cite with those labels only.
2. Parser extracts `citations: ["S1","S3"]` from the JSON and also scans the answer text for `[S#]` markers.
3. Each label → `label_map` → `chunk_id` → `(filename, page, chunk_index)`.
4. Labels not in the map ⇒ `invalid_citations` (counted as a failure type); citations to chunks are displayed as `filename, p. N`.
5. Evaluation adds a **citation check** (advanced): is the cited chunk one that covers an evidence span (for answerable questions)? Reported as *citation precision*.

---

## 8. Error Handling Flow

```mermaid
flowchart TD
    A["Operation"] --> B{"Error type"}
    B -- "Unsupported / oversize file" --> C["Typed IngestionError - user message, skip file, continue batch"]
    B -- "Corrupt / empty / encrypted" --> D["Typed IngestionError - log WARNING with doc_id, skip, continue"]
    B -- "Embedder or Chroma failure" --> E["Rollback partial doc - VectorStoreError - log ERROR"]
    B -- "LLM 429 or 5xx or timeout" --> F{"Attempts left?"}
    F -- yes --> G["Sleep: exponential backoff with jitter, honour Retry-After"]
    G --> A
    F -- no --> H["Raise LLMError subtype"]
    B -- "LLM invalid JSON" --> I["One repair attempt with stricter instruction"]
    I --> J{"Parsed?"}
    J -- no --> K["LLMResponseFormatError"]
    J -- yes --> L["Continue"]
    B -- "Embedding model mismatch" --> M["Fail fast: ConfigError - tell user to re-index"]
    H --> N{"Context"}
    K --> N
    N -- "Interactive UI" --> O["Show friendly error + retry button; chunks still shown if retrieval succeeded"]
    N -- "Evaluation run" --> P["Record error on query, exclude from answer metrics, count exclusions, continue"]
```

Retry policy defaults: 4 attempts, base delay 1 s, factor 2, jitter ±25 %, cap 30 s, per-call timeout 30 s (all in env/config). Non-retryable: authentication errors (401/403), invalid request (400) — fail immediately with a clear message.

---

## 9. Streamlit Interaction Flow (summary)

1. App start: `main.py` builds `AppContext` via `@st.cache_resource` (embedder, Chroma client, registry, BM25 indexes).
2. Upload: files held in `st.session_state["pending"]`; ingestion runs once per `(filename, sha256)` (guard prevents re-processing on rerun); status shown per file.
3. Question submit: calls `RAGPipeline.answer`; result stored in `st.session_state["history"]`; rendering reads from session state, so reruns do not re-call the LLM.
4. Dashboard: lists `experiments/results/*/summary.json` (cached with `st.cache_data`, TTL short); partial runs (no `summary.json`) are shown as "in progress/failed" and never parsed as complete.
