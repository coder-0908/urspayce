# TECH_STACK.md — Detailed Technology Stack

Related: [DECISION](DECISION.md) · [ARCHITECTURE](ARCHITECTURE.md) · [CONSTRAINTS](CONSTRAINTS.md)

Library versions are intentionally **not pinned in this document**: versions and APIs change (Chroma, RAGAS and the Gemini SDK in particular). Pin exact versions with `pip freeze` after the first successful install in Phase 1–3, and record them in `requirements.txt`.

**Recommended Python:** 3.11 (3.10–3.12 expected to work; confirm PyTorch/Chroma wheels before using 3.12+).

---

## 1. Core Technologies

### Python 3.11 — *Mandatory*
- **Purpose:** implementation language. **Why required:** all chosen ML/UI libraries are Python-native.
- **Alternatives:** TypeScript, Go. **Pros:** ecosystem, stdlib `tomllib`/`sqlite3`/`logging`. **Cons:** slower runtime, dependency weight.
- **Integration:** every component.

### Streamlit — *Mandatory (UI)*
- **Purpose:** chat page + dashboard. **Why:** fastest path to a clean Python-only UI with native chat widgets.
- **Alternatives:** Gradio, Dash, FastAPI+React. **Pros:** minimal code, caching decorators, Plotly support. **Cons:** rerun model, no auth, limited layout control.
- **Integration:** calls `RAGPipeline`, `IngestionService`, `ReportBuilder`; reads `experiments/results/`.

### ChromaDB — *Mandatory*
- **Purpose:** persistent vector store for chunk text, embeddings and metadata. **Why:** specified by the brief; embedded mode.
- **Alternatives:** FAISS, Qdrant, pgvector, LanceDB, NumPy+SQLite. **Pros:** simple API, metadata, persistence. **Cons:** scalar-only metadata, version churn, weak concurrency.
- **Integration:** behind `VectorStore`; feeds BM25 via `get_all`.

### sentence-transformers (+ PyTorch, Hugging Face tokenizers) — *Mandatory*
- **Purpose:** run `all-MiniLM-L6-v2` for embeddings; provide the tokenizer used for chunk sizing; provide `CrossEncoder` for optional reranking.
- **Alternatives:** `fastembed` (ONNX, lighter), hosted embedding APIs, `transformers` directly. **Pros:** standard, simple. **Cons:** heavy install (PyTorch).
- **Integration:** `Embedder` implementation; `Chunker` token counter; `Reranker`.

### Embedding model `sentence-transformers/all-MiniLM-L6-v2` — *Mandatory (initial)*
- **Purpose:** 384-dim sentence embeddings. **Why:** brief; small and fast on CPU.
- **Alternatives:** `bge-small-en`, `e5-small`, `all-mpnet-base-v2`, API embedders. **Pros:** tiny, fast. **Cons:** short effective context (256 default / 512 max), dated quality. **Integration:** DEC-004 (truncation handling).

### rank_bm25 — *Mandatory*
- **Purpose:** BM25 keyword retrieval. **Why:** simple, readable, adequate for ≤ 10⁴ chunks.
- **Alternatives:** `bm25s`, SQLite FTS5, Whoosh/Tantivy, Elasticsearch. **Pros:** tiny. **Cons:** in-memory, lightly maintained, no stemming built in.
- **Integration:** `BM25Retriever`; chunks sourced from Chroma.

### PyMuPDF — *Mandatory (PDF)*
- **Purpose:** per-page text extraction with page numbers. **Why:** fast, good text order options.
- **Alternatives:** `pypdf` (BSD, slower/less accurate), `pdfminer.six`, `pdfplumber`, Unstructured. **Pros:** speed, block extraction. **Cons:** **AGPL-3.0** licence; no OCR.
- **Integration:** `PdfLoader` behind `Loader`.

### LLM provider SDK (Google Gemini SDK first) — *Mandatory (one provider)*
- **Purpose:** generation and judging calls. **Why:** author's existing familiarity (DEC-005).
- **Alternatives:** OpenAI, Anthropic, local Ollama. **Pros:** hosted quality, no local GPU. **Cons:** cost, quotas, data egress, non-determinism, model deprecations.
- **Integration:** `GeminiClient` implements `LLMClient`; wrapped by retry and cache decorators. Model name from `LLM_MODEL`.

### Pydantic (v2) — *Mandatory*
- **Purpose:** validate dataset, LLM JSON outputs, run summaries. **Why:** precise schema validation with clear errors; usually already a transitive dependency of the LLM SDK/RAGAS.
- **Alternatives:** dataclasses + manual checks, `jsonschema`. **Cons:** another API surface.

### SQLite (stdlib `sqlite3`) — *Mandatory*
- **Purpose:** document registry and LLM cache. **Why:** zero dependency, transactional. **Alternatives:** JSON files, Postgres. **Cons:** single-writer.

### python-dotenv — *Mandatory*
- **Purpose:** load `.env`. **Alternatives:** OS env only, pydantic-settings. **Cons:** none material.

### Pandas — *Mandatory*
- **Purpose:** aggregate run records, build comparison tables, CSV export, dashboard tables. **Alternatives:** Polars, plain `csv`. **Cons:** heavy but standard.

### Plotly — *Mandatory (dashboard charts)*
- **Purpose:** interactive charts in Streamlit. **Alternatives:** Matplotlib, Altair, Streamlit native charts. **Pros:** interactive, good bar/line/scatter. **Cons:** static export needs extra packages.

### Matplotlib — *Optional*
- **Purpose:** static PNG charts for README/report. **Why optional:** avoids needing Plotly's static-export dependency.

### pytest (+ pytest-cov) — *Mandatory (dev)*
- **Purpose:** unit/integration tests, markers `slow`, `live`. **Alternatives:** unittest. **Integration:** fixtures generate synthetic documents.

### ruff, mypy — *Recommended (dev)*
- **Purpose:** lint/format and static typing to enforce NFR-07. **Alternatives:** flake8+black, pyright.

### RAGAS — *Optional*
- **Purpose:** faithfulness cross-check on a subset. **Why optional:** heavy, API-unstable, extra LLM calls (DEC-011). **Alternatives:** custom judge only (primary). **Integration:** `evaluation/ragas_adapter.py`, lazy import; listed in `requirements-optional.txt`.

### Cross-encoder reranker model (via sentence-transformers) — *Optional (Advanced)*
- **Purpose:** rerank hybrid top-30 (Exp 4). **Alternatives:** LLM rerank, hosted rerank APIs. **Cons:** latency, memory, sequence limit. Exact model chosen in Phase 6.

### Git / GitHub — *Mandatory*
- **Purpose:** version control, review history, issue tracking. Dataset and configs are versioned; run metadata records commit hash.

### Docker — *Optional*
- **Purpose:** reproducible hosted deployment. **Cons:** image size with PyTorch.

### GitHub Actions — *Optional*
- **Purpose:** CI for lint, type check, fast tests, secret scan (no live API tests).

### Not used (deliberately)
LangChain, LlamaIndex, Haystack (DEC-017) · FastAPI (no HTTP boundary needed in MVP) · Redis/Celery · Elasticsearch · Tenacity (retry implemented in ~30 lines) · Hydra/YAML configs (TOML is in the stdlib).

---

## 2. Proposed `requirements.txt`

```text
# Core runtime — pin exact versions with `pip freeze` after the first working install
streamlit
chromadb
sentence-transformers          # brings PyTorch, transformers, tokenizers
rank-bm25
pymupdf
pydantic>=2
python-dotenv
pandas
plotly
google-genai                   # provider SDK for the first LLMClient; verify current package name
numpy

# Development
pytest
pytest-cov
ruff
mypy
```

`requirements-optional.txt`:
```text
ragas              # faithfulness cross-check (Advanced)
matplotlib         # static report figures
pip-audit          # dependency vulnerability scan
```
Note: verify the provider SDK package name and API at implementation time; it has changed across SDK generations.

## 3. Suggested Development Tools

VS Code or PyCharm · `ruff` (lint + format) · `mypy` (strict on `src/`) · `pre-commit` (ruff, trailing whitespace, secret scan such as gitleaks) · Mermaid preview extension for the docs · a JSON viewer for run artefacts · `jq` for ad-hoc inspection of `queries.jsonl`.

## 4. Local Development Setup

1. Install Python 3.11; create and activate `.venv`.
2. `pip install -r requirements.txt` (CPU PyTorch wheel if the default is too large).
3. Copy `.env.example` → `.env`; set provider, model and key.
4. Run `pytest -m "not slow and not live"` — passes with the fake LLM and no network (the embedder model download is only needed for `slow` tests).
5. Ingest a few fixture documents and run `python -m src.cli query …`.
6. Launch `streamlit run app/main.py`.
First run downloads the embedding model (internet needed once; later cached by Hugging Face).

## 5. Deployment Recommendations

| Option | When | Notes |
|---|---|---|
| Local only (default) | Development, evaluation, portfolio demo via screenshots/video | No hosting cost; no data exposure beyond LLM API |
| Docker image | Reproducible runs on another machine | Use CPU PyTorch; mount `vectorstore/`, `data/` as volumes; pass key via env |
| Streamlit Community Cloud / Hugging Face Spaces | Optional public demo | Ephemeral disk ⇒ rebuild index at start or ship a tiny prebuilt corpus; platform secrets for API key; disable uploads or rate-limit; check RAM against PyTorch |
| Static report | Share experiment results without hosting an app | Export tables/figures from `report` into the README |

Decision is provisional (DEC-015); the hosted demo is not a success criterion.

## 6. Estimated API and Infrastructure Cost Categories

| Category | Driver | Estimate method |
|---|---|---|
| Generation tokens | #questions × #configs × (k × chunk_size + ~300 overhead) input + ~150–400 output | Formula in CONSTRAINTS §3; ≈ 1.5 M input tokens for the mandatory suite (estimate) |
| Judge tokens | one call per answered question: context + answer + instructions | ≈ 1.5 M input tokens for the suite (estimate) |
| Development/iteration calls | prompt tuning on `dev` split, smoke tests | Budget separately (e.g., 10–20 % of suite) |
| Optional RAGAS | several calls per sample | Subset only |
| Embeddings | local CPU | No API cost; electricity/time only |
| Reranker | local CPU | No API cost; latency |
| Storage | vectors + text for ≤ 10⁴ chunks, caches, run artefacts | Small (well under 1 GB; verify) |
| Hosting | optional | Free tier may suffice if memory fits; otherwise paid small instance |

Convert tokens to money using the provider's **current** price list and free-tier limits *(verify)*; record the price table used in the run config so `estimated_cost_usd` is reproducible.

## 7. Technology ↔ Component Map

| Component | Technologies |
|---|---|
| Ingestion | PyMuPDF, stdlib, sentence-transformers tokenizer, SQLite |
| Embeddings | sentence-transformers, PyTorch |
| Vector store | ChromaDB |
| Retrieval | ChromaDB, rank_bm25, (optional) CrossEncoder |
| Generation | provider SDK, SQLite cache, Pydantic |
| Evaluation | Pydantic, Pandas, provider SDK (judge), (optional) RAGAS |
| Experiments/reporting | tomllib, Pandas, Plotly, (optional) Matplotlib |
| UI | Streamlit, Plotly, Pandas |
| Quality | pytest, ruff, mypy, pre-commit |
