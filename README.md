# RAG Answer Quality Lab

A Retrieval-Augmented Generation (RAG) question-answering system over a curated document collection — **plus an automated evaluation harness** that measures how well it retrieves and how faithfully it answers, and compares chunking, top-k and retrieval strategies with reproducible experiments.

> **Project status: MVP implemented; no benchmark results published yet.** The design is in [`docs/`](docs/). Commands below run against the implementation in `src/` and `app/`. Results, screenshots, and failure-analysis entries are added only when produced by real runs.

## Problem Statement

LLMs can state unsupported facts. RAG grounds them in retrieved documents, but a RAG pipeline can still fail silently: wrong passages retrieved, evidence split across chunks, answers that go beyond the context, wrong citations, or answers where the system should have said "I don't know". This project makes those failure modes **measurable**.

## Features

- **Ingestion:** PDF / TXT / Markdown upload, per-page extraction (PyMuPDF), token-aware configurable chunking, duplicate prevention (content hash), delete and re-index, graceful handling of corrupt/empty/unsupported files.
- **Retrieval:** dense (sentence-transformers + ChromaDB), BM25, and hybrid (Reciprocal Rank Fusion); optional cross-encoder reranking; one `Retriever` interface.
- **Generation:** provider-agnostic `LLMClient` (Gemini first), grounded prompt, cited answers (`[S#]` → file + page), abstention when context is insufficient, retries/backoff/timeouts.
- **Evaluation:** Hit-Rate@3/5/10 at **document and chunk level**, LLM-as-judge **faithfulness**, abstention accuracy, latency, token usage/cost; versioned dataset with evidence spans; judge calibration.
- **Experiments:** chunk size (300/500/800), top-k (3/5/10), retrieval strategy (dense/BM25/hybrid), optional reranking — config-driven, cached, reproducible.
- **Failure analysis:** structured write-up of real failures with verified/unverified fixes.
- **Streamlit UI:** RAG chat page and evaluation dashboard.

## Architecture

```mermaid
flowchart LR
    U["User"] --> UI["Streamlit: chat + dashboard"]
    UI --> P["RAGPipeline"]
    CLI["CLI"] --> P
    CLI --> E["Evaluation / Experiment runners"]
    E --> P
    P --> R["Retrievers: dense, BM25, hybrid, rerank"]
    R --> V[("ChromaDB")]
    P --> G["Generator + citations"]
    G --> L(["LLM API"])
    E --> D[("Eval dataset")]
    E --> O[("experiments/results")]
    UI --> O
```
Details: [ARCHITECTURE](docs/ARCHITECTURE.md) · [FLOW](docs/FLOW.md).

## Technology Stack

Python 3.11 · Streamlit · ChromaDB · sentence-transformers (`all-MiniLM-L6-v2`) · rank_bm25 · PyMuPDF · Gemini API via `LLMClient` abstraction · Pydantic · Pandas · Plotly · Pytest · (optional) RAGAS, cross-encoder reranker. Full list and rationale: [TECH_STACK](docs/TECH_STACK.md).

## Project Structure

```
rag-answer-quality-lab/
├── app/            main.py, chatbot.py, dashboard.py, components.py
├── src/            cli.py, config.py, models.py, pipeline.py, ingestion/, embeddings/, retrieval/, generation/, evaluation/, experiments/, utils/
├── data/           raw_documents/ (git-ignored; MANIFEST.csv), processed_documents/, evaluation/dataset_v1.0.0.json
├── vectorstore/    git-ignored: chroma/, registry.sqlite
├── experiments/    configs/*.toml, results/<run_id>/
├── tests/          unit/, integration/, fixtures/
├── docs/           PRD, DECISION, FLOW, BUG, ARCHITECTURE, CONSTRAINTS, TECH_STACK (+ FAILURE_ANALYSIS later)
├── .env.example  requirements.txt  requirements-optional.txt  pyproject.toml
```

## Installation

```bash
python3.11 -m venv .venv            # Python 3.11-3.13
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# optional extras (RAGAS cross-check, plotting extras)
pip install -r requirements-optional.txt
# run from the repository root
pytest -m "not slow and not live"
```
If PyTorch downloads a large GPU build, install the CPU wheel first following the official PyTorch instructions, then run the `pip install` above.

**Sample corpus and offline mode.** A small synthetic corpus lives in `data/raw_documents/sample_corpus/` with `data/raw_documents/MANIFEST.csv` and `data/evaluation/dataset_v1.0.0.json` (12 questions). Replace it with your 20–30 document corpus for real experiments. For an offline demo without model downloads or API keys, set `EMBEDDING_MODEL=hash` and `LLM_PROVIDER=fake` / `JUDGE_PROVIDER=fake` in the environment.

## Environment Setup and API Key

```bash
cp .env.example .env     # Windows: copy .env.example .env
```
Edit `.env` (never commit it):

```
LLM_PROVIDER=gemini
LLM_MODEL=<model name from your provider's current list>
GEMINI_API_KEY=<your key>
JUDGE_PROVIDER=gemini
JUDGE_MODEL=<ideally a different model than LLM_MODEL>
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
LLM_TIMEOUT_S=30
LLM_MAX_RETRIES=4
LLM_CACHE_ENABLED=true
MAX_UPLOAD_MB=25
MAX_RUN_COST_USD=
LOG_LEVEL=INFO
```
`.env.example` lists every variable. Check your provider's current quotas and pricing before running full experiments.

## Document Ingestion

Place your 20–30 documents in `data/raw_documents/` and list them (title, source URL, licence) in `data/raw_documents/MANIFEST.csv`. The included synthetic sample corpus can be indexed with:

```bash
python -m src.cli ingest --path data/raw_documents/sample_corpus --chunk-size 500 --chunk-overlap 50
```

```bash
python -m src.cli ingest --path data/raw_documents --chunk-size 500 --chunk-overlap 50
python -m src.cli list-docs
python -m src.cli delete-doc --doc-id <doc_id>
python -m src.cli reindex --chunk-size 300 --chunk-overlap 30
```
Ingesting an already-indexed file is a no-op. Corrupt or unsupported files are reported and skipped. You can also upload files in the app.

## Running the App

```bash
streamlit run app/main.py
```
Pages: **RAG Chat** (upload, document list, ask, citations, retrieved chunks) and **Evaluation Dashboard** (run history, Hit-Rate, faithfulness, comparisons, failed queries).

## Asking a Question from the CLI

```bash
python -m src.cli query "<your question>" --strategy hybrid --top-k 5
```

## Running the Evaluation

```bash
python -m src.cli dataset-validate --path data/evaluation/dataset_v1.0.0.json
python -m src.cli eval --config experiments/configs/baseline.toml            # full dataset
python -m src.cli eval --config experiments/configs/baseline.toml --split dev
python -m src.cli judge-calibrate                                              # judge vs. human labels
```
Outputs are written to `experiments/results/<run_id>/` (`config.json`, `metadata.json`, `queries.jsonl`, `summary.json`). Re-running with the same config uses the LLM cache.

## Running Experiments

```bash
python -m src.cli experiment --config experiments/configs/exp1_chunk_size.toml
python -m src.cli experiment --config experiments/configs/exp2_top_k.toml
python -m src.cli experiment --config experiments/configs/exp3_strategy.toml
python -m src.cli experiment --config experiments/configs/exp4_rerank.toml     # optional
python -m src.cli report --experiment exp1_chunk_size
```
Expected cost for the mandatory suite is on the order of 480 generation + 480 judge calls (8 distinct generation configurations × ~60 questions); see [CONSTRAINTS](docs/CONSTRAINTS.md) for the token estimate.

## Evaluation Metrics

| Metric | Definition | Status |
|---|---|---|
| Hit-Rate@k (doc level) | % of answerable queries with ≥ 1 top-k chunk from an expected document | Mandatory |
| Hit-Rate@k (chunk level) | % of answerable queries with ≥ 1 top-k chunk covering ≥ 50 % of an evidence span | Mandatory |
| Faithfulness | mean fraction of answer claims judged supported by the retrieved context (LLM judge) | Mandatory |
| Abstention accuracy / over-abstention | correct refusals on unanswerable / wrong refusals on answerable | Collected by default |
| Latency, tokens, estimated cost | per stage, from provider usage data | Collected by default |
| Context precision/recall (span-based), answer relevancy, RAGAS cross-check | see PRD §10 | Optional |

**Limitations of LLM-based evaluation:** the judge can be wrong or inconsistent, may favour its own model family, can be swayed by wording and answer length, and measures *support by context*, not *truth* or *usefulness*. Reported faithfulness is therefore accompanied by a judge-calibration report and should be read as an estimate. With ~50 answerable questions, differences of a few percentage points are within sampling noise.

## Example Usage

```text
$ python -m src.cli query "<a question about your corpus>" --strategy hybrid --top-k 5
Answer:    <generated answer with [S1] [S3] markers>
Sources:   S1 <filename>, p.<n>   S3 <filename>, p.<n>
Retrieved: 5 chunks (rank, score, dense_rank, bm25_rank)
```
(Format illustration only — not real output.)

## Results Table Template

Fill from `experiments/results/reports/` after real runs; do not hand-edit numbers.

| Run ID | Chunk | k | Strategy | Rerank | Hit@3 (doc / chunk) | Hit@5 | Hit@10 | Faithfulness | Abstention acc. | p50 latency | Tokens |
|---|---|---|---|---|---|---|---|---|---|---|---|
| _baseline_ | 500 | 5 | dense | no | — | — | — | — | — | — | — |
| | | | | | | | | | | | |

## Screenshots

_Placeholders — add real screenshots after Phase 7._
- `docs/img/chat.png` — RAG chat page
- `docs/img/dashboard.png` — evaluation dashboard

## Limitations

- Text-extractable PDFs only (no OCR); tables and multi-column layouts may extract poorly.
- English-oriented embedding model with a short effective context; large chunks are partly truncated for dense retrieval (documented in DEC-004).
- Small evaluation set ⇒ wide confidence intervals; results apply to this corpus only.
- LLM-judge evaluation is approximate; closed-book leakage is possible.
- No authentication or multi-user support; documents and questions are sent to a third-party LLM API.

## Future Improvements

Longer-context or domain-tuned embedders · query rewriting and multi-turn memory · parent-document retrieval · MMR / de-duplication · OCR ingestion · local LLM provider · CI regression evaluation · hosted demo.

## Testing

```bash
pytest -m "not slow and not live"
pytest -m slow        # real embedder, fake LLM
pytest -m live        # real API; consumes quota
ruff check . && mypy src
```

## Contributing

1. Open an issue describing the change. 2. Branch from `main`. 3. Add/adjust tests; run `pytest`, `ruff`, `mypy`. 4. Update the relevant document in `docs/` if behaviour or decisions change (DECISION.md entries are append-only; mark superseded ones). 5. Never commit `.env`, documents without redistribution rights, or fabricated results.

## License Considerations

Choose a licence for the code (MIT or Apache-2.0 suggested) and add `LICENSE`. **PyMuPDF is AGPL-3.0** (commercial licence available) — review obligations before redistributing a hosted service, or swap to a permissive PDF library via the `Loader` interface. Corpus documents keep their own licences (recorded in `MANIFEST.csv`); check embedding-model and LLM-provider terms too.
