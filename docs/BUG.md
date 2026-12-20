# BUG.md — Bug Tracking and Known Issues

Related: [ARCHITECTURE](ARCHITECTURE.md) · [FLOW](FLOW.md) · [CONSTRAINTS](CONSTRAINTS.md)

## 0. Status Summary

- **Confirmed bugs: 0.** No code exists yet, so nothing has been observed failing.
- **Anticipated risks: 43** (below). Every entry is a *prediction* based on known behaviour of the chosen libraries or on general RAG practice. Each must be confirmed (reproduced) before it is promoted to a bug.
- **Lifecycle:** `Anticipated` → `Mitigated (designed in)` → `Confirmed` (reproduced; gets a `BUG-###` ID and a regression test) → `Fixed` / `Won't fix`.
- **IDs:** `RISK-<AREA>-<nn>` for anticipated risks; `BUG-<nnn>` is reserved for confirmed defects. Area codes: ING ingestion, CHK chunking, EMB embeddings, DB vector store, RET retrieval, GEN generation, EVAL evaluation, UI Streamlit, DEP deployment/ops.
- **Severity:** Critical (data loss / invalid results published) · High (wrong results or crash in main flow) · Medium (degraded experience, workaround exists) · Low (cosmetic). **Priority:** P0 fix before MVP, P1 before experiments, P2 before release, P3 backlog.
- A "Documented limitation" tag marks risks that come from published library/model behaviour that should still be verified empirically against the pinned versions.

---

## 1. Confirmed Bugs

_None._ Template for when one occurs:

```
### BUG-001 — <title>
Found in: <commit / run_id>   Severity: <>   Priority: <>   Status: Confirmed
Steps to reproduce: 1… 2… 3…
Expected: …   Actual: …   Root cause: …   Fix / PR: …   Regression test: tests/…
```

---

## 2. Anticipated Risks

### Ingestion and PDF extraction

#### RISK-ING-01 — Corrupt or encrypted PDF aborts a batch ingest
- **Severity/Priority:** High / P0 · **Status:** Mitigated by design (typed errors, per-file try/except) — to be tested
- **Description:** PyMuPDF raises on malformed/encrypted files; an unguarded loop would stop the whole batch.
- **Repro (when implemented):** ingest a folder containing a truncated PDF and a valid one.
- **Expected:** corrupt file reported and skipped; valid file indexed. **Potential:** exception, partial batch.
- **Solution:** catch `CorruptDocumentError` per file; fixtures with corrupt/encrypted PDFs in tests.

#### RISK-ING-02 — Scanned (image-only) PDF yields no text
- **Severity/Priority:** Medium / P1 · **Status:** Anticipated
- **Description:** No OCR in scope ⇒ extraction returns empty or near-empty text; document could be "indexed" with zero useful chunks.
- **Expected:** `EmptyDocumentError` with message "no extractable text". **Potential:** silent empty document in registry.
- **Solution:** reject if total extracted chars < threshold (e.g., 200); corpus spot-check in Phase 1.

#### RISK-ING-03 — Wrong reading order / merged columns in multi-column PDFs
- **Severity/Priority:** High / P1 · **Status:** Anticipated
- **Description:** Academic PDFs with two columns can interleave lines; chunks become incoherent, harming retrieval and faithfulness and invalidating evidence quotes.
- **Expected:** text in reading order. **Potential:** garbled chunks.
- **Solution:** use block-sorted extraction (PyMuPDF block mode, sort by column), inspect extracted text of every corpus document during Phase 1, prefer single-column sources; record extraction settings in metadata.

#### RISK-ING-04 — Headers, footers, page numbers, hyphenation pollute text
- **Severity/Priority:** Medium / P2 · **Status:** Anticipated
- **Description:** Repeated headers match BM25 queries spuriously; hyphenated line breaks split terms (`retriev- al`).
- **Solution:** de-hyphenate, optionally strip lines repeated on > 50 % of pages; unit tests on fixtures.

#### RISK-ING-05 — Text-file encoding errors
- **Severity/Priority:** Medium / P2 · **Status:** Anticipated
- **Description:** Non-UTF-8 `.txt` raises `UnicodeDecodeError`.
- **Solution:** try UTF-8 (with BOM), then fall back to `cp1252`/`latin-1` with a logged warning; else `CorruptDocumentError`.

#### RISK-ING-06 — Duplicate content under different bytes or names
- **Severity/Priority:** Medium / P2 · **Status:** Anticipated
- **Description:** Hash-based dedup catches identical bytes only; re-saved PDFs of the same paper get different hashes and both are indexed, duplicating chunks in top-k.
- **Expected (MVP):** exact duplicates rejected. **Potential:** near-duplicates accepted.
- **Solution:** document as known limitation; optional text-hash (hash of normalised extracted text) as second check; manifest review in Phase 1.

#### RISK-ING-07 — Partial ingestion leaves orphan chunks
- **Severity/Priority:** High / P0 · **Status:** Mitigated by design (rollback; registry written last; consistency check)
- **Description:** Failure between Chroma upsert and registry write could leave chunks without a registry row, or the reverse.
- **Repro:** inject exception after `ChromaStore.add`.
- **Expected:** no chunks for that `doc_id`. **Solution:** rollback + `check_consistency()` on startup; integration test with fault injection.

#### RISK-ING-08 — Large file exhausts memory or time
- **Severity/Priority:** Medium / P2 · **Status:** Anticipated
- **Description:** A 500-page PDF embedded in one batch on CPU may spike RAM.
- **Solution:** upload cap (25 MB default), page-wise processing, embedding batch size from config, progress reporting.

### Chunking

#### RISK-CHK-01 — Chunk boundary splits the evidence span
- **Severity/Priority:** High / P1 · **Status:** Anticipated (expected failure category for analysis)
- **Description:** Answer-bearing sentence(s) split across two chunks, so neither chunk alone supports the answer; chunk-level hit may fail while doc-level hit succeeds.
- **Expected:** overlap and ≥ 50 % coverage rule reduce impact. **Solution:** measure; compare sizes/overlaps; consider sentence-aligned boundaries.

#### RISK-CHK-02 — Chunks longer than the embedder's sequence limit are silently truncated
- **Severity/Priority:** High / P0 · **Status:** Documented limitation (model card), to be verified on pinned version
- **Description:** all-MiniLM-L6-v2 defaults to 256 word-pieces (hard limit 512). Chunks of 300/500/800 tokens are partly or entirely un-embedded; Experiment 1's dense results would reflect truncation, not chunk size.
- **Repro:** embed a 500-token text and a 256-token prefix of it; compare vectors (expect near-identical with default settings).
- **Expected:** truncation detected and reported. **Solution:** DEC-004: set `max_seq_length=512`, store `truncated_by_embedder`, report fraction per chunk size, interpret Exp 1 accordingly; optional side-experiment with a longer-context embedder.

#### RISK-CHK-03 — Token counts differ between chunker and embedder
- **Severity/Priority:** Medium / P1 · **Status:** Mitigated by design (chunker uses embedder tokenizer)
- **Solution:** one `token_counter` injected from the `Embedder`; unit test asserting counts equal.

#### RISK-CHK-04 — Zero-progress or infinite loop when overlap ≥ chunk size (or a single huge token run)
- **Severity/Priority:** High / P0 · **Status:** Mitigated by design (config validation + progress guard)
- **Solution:** `0 ≤ overlap < size` validated; property test with random inputs asserting termination.

#### RISK-CHK-05 — Empty or tiny tail chunks
- **Severity/Priority:** Low / P3 · **Status:** Anticipated
- **Solution:** merge tails < N tokens into previous chunk (same page); never emit whitespace-only chunks.

### Embeddings and vector store

#### RISK-EMB-01 — Embedding dimension / model mismatch between index and query
- **Severity/Priority:** Critical / P0 · **Status:** Mitigated by design (collection metadata + guard)
- **Description:** Changing `EMBEDDING_MODEL` and querying an old collection yields an error at best and meaningless similarity at worst (equal dimensions, different spaces).
- **Repro:** index with model A, set env to model B, query.
- **Expected:** `EmbeddingModelMismatchError` with instruction to re-index. **Solution:** model id/dim stored in collection metadata, checked at open; model slug in collection name.

#### RISK-EMB-02 — Query and document embeddings not normalised consistently
- **Severity/Priority:** Medium / P1 · **Status:** Anticipated
- **Solution:** normalise in one place (`Embedder`); test that vectors have unit norm and that cosine = dot.

#### RISK-DB-01 — Chroma rejects `None` / non-scalar metadata
- **Severity/Priority:** Medium / P1 · **Status:** Documented limitation
- **Description:** `page=None` for TXT/MD would fail on upsert.
- **Solution:** sentinel `-1`; metadata builder with type assertions; unit test for each source type.

#### RISK-DB-02 — Persistence corruption or lock contention with multiple processes
- **Severity/Priority:** High / P1 · **Status:** Anticipated
- **Description:** CLI evaluation and the Streamlit app both opening the same persistent directory; concurrent writes or version upgrades may fail or corrupt.
- **Solution:** single-writer rule documented; evaluation uses read-only access after collections exist; pin Chroma version; backup `vectorstore/` before upgrades; collections can always be rebuilt from `processed_documents/`.

#### RISK-DB-03 — Stale BM25 index after delete/re-index
- **Severity/Priority:** High / P0 · **Status:** Mitigated by design (invalidate hooks)
- **Description:** BM25 built in memory could keep returning deleted chunks.
- **Repro:** query, delete a doc, query again in same process.
- **Expected:** deleted chunks never returned. **Solution:** `invalidate()` on write; index keyed by collection + count/version; integration test.

#### RISK-DB-04 — Collection / config drift
- **Severity/Priority:** Medium / P2 · **Status:** Anticipated
- **Description:** A run's recorded chunk config does not match the collection actually queried.
- **Solution:** collection name derived from config; run metadata stores collection name and chunk count; runner asserts match.

### Retrieval

#### RISK-RET-01 — Dense retrieval misses exact-term queries (IDs, acronyms, numbers)
- **Severity/Priority:** Medium / P1 · **Status:** Anticipated (motivation for BM25/hybrid)
- **Solution:** measured by Exp 3; failure cases recorded.

#### RISK-RET-02 — BM25 tokenisation mismatch (case, punctuation, hyphens, no stemming)
- **Severity/Priority:** Medium / P1 · **Status:** Anticipated
- **Solution:** documented tokenizer with unit tests; optional stemming later (would require re-evaluation).

#### RISK-RET-03 — Hybrid fusion under-performs its components
- **Severity/Priority:** Medium / P1 · **Status:** Anticipated
- **Description:** RRF with untuned `rrf_k`/pool may be worse than the best single retriever on this corpus.
- **Solution:** report honestly; optional sensitivity check; weighted fusion fallback.

#### RISK-RET-04 — Near-duplicate chunks (overlap, repeated boilerplate) fill top-k
- **Severity/Priority:** Medium / P2 · **Status:** Anticipated
- **Description:** Overlapping neighbours of the same passage crowd out diverse evidence at small k.
- **Solution:** observe in failure analysis; optional MMR or neighbour-collapse as future work.

### Generation

#### RISK-GEN-01 — Hallucinated or over-extended answers
- **Severity/Priority:** High / P1 · **Status:** Anticipated (primary subject of measurement)
- **Solution:** grounded prompt, low temperature, faithfulness metric, failure analysis.

#### RISK-GEN-02 — Incorrect or invented citations
- **Severity/Priority:** High / P0 · **Status:** Partly mitigated by design (labels `S#`, validated against label map)
- **Description:** Model may cite a label not present, cite a chunk that does not support the sentence, or omit citations.
- **Solution:** invalid labels flagged; citation precision metric (advanced); UI shows cited chunk text.

#### RISK-GEN-03 — Failure to abstain / over-abstention
- **Severity/Priority:** High / P1 · **Status:** Anticipated
- **Solution:** abstention accuracy and over-abstention rate reported; prompt tuned on `dev` split only.

#### RISK-GEN-04 — Malformed JSON from the LLM
- **Severity/Priority:** Medium / P0 · **Status:** Mitigated by design (JSON mode, Pydantic validation, one repair retry)
- **Solution:** tolerant parser (strip code fences); counted as `LLMResponseFormatError`; fake-LLM tests with bad outputs.

#### RISK-GEN-05 — API failures: 429 rate limits, timeouts, 5xx, quota exhaustion
- **Severity/Priority:** High / P0 · **Status:** Mitigated by design (retry/backoff, typed errors, per-query capture)
- **Repro:** fake client raising 429 N times; real run with low quota.
- **Expected:** bounded retries, run completes with errors recorded. **Potential:** crashed run, lost partial results.
- **Solution:** append-only JSONL; resumable runs (skip question IDs already recorded); cost/quota guard.

#### RISK-GEN-06 — Prompt injection from document content
- **Severity/Priority:** Medium / P2 · **Status:** Anticipated
- **Solution:** untrusted-data framing, instruction to ignore embedded instructions, no tools; test with a fixture containing an injection string.

#### RISK-GEN-07 — Prompt exceeds the model context (k=10 × 800 tokens + overhead)
- **Severity/Priority:** Medium / P1 · **Status:** Anticipated (≈ 8k+ context tokens; usually within limits, but verify for the chosen model)
- **Solution:** pre-flight token estimate; drop lowest-ranked chunks with logged warning and `context_truncated` flag in the record.

### Evaluation

#### RISK-EVAL-01 — LLM judge inconsistent, biased, or wrong
- **Severity/Priority:** High / P1 · **Status:** Documented limitation
- **Description:** Verdicts vary with wording; self-preference when judge and generator share a model family; verbosity bias; may judge against world knowledge instead of context.
- **Solution:** temperature 0, cache, calibration on ≥ 20 human-labelled answers, separate judge model where possible, publish limitations, never present faithfulness as ground truth.

#### RISK-EVAL-02 — Evidence quotes no longer resolve after extraction or normalisation changes
- **Severity/Priority:** High / P0 · **Status:** Mitigated by design (validator + corpus hash)
- **Solution:** `dataset-validate` command in CI/test; version bump required when extraction logic changes.

#### RISK-EVAL-03 — Small dataset ⇒ noisy metrics
- **Severity/Priority:** High / P1 · **Status:** Anticipated
- **Description:** With n ≈ 50 answerable questions, a hit-rate of 80 % has a 95 % sampling interval of roughly ±11 percentage points (normal approximation), so small differences between configurations are not interpretable.
- **Solution:** report counts alongside percentages; bootstrap CIs; paired comparisons; avoid claims on differences within noise.

#### RISK-EVAL-04 — Parametric-knowledge leakage
- **Severity/Priority:** Medium / P1 · **Status:** Anticipated
- **Description:** If the LLM knows the document content from pretraining, correct answers do not prove retrieval quality.
- **Solution:** choose less-famous documents; optional closed-book baseline; include unanswerable questions.

#### RISK-EVAL-05 — Tuning on the evaluation set
- **Severity/Priority:** Medium / P1 · **Status:** Anticipated
- **Solution:** `dev`/`test` split; freeze dataset before experiments; report `test` only.

#### RISK-EVAL-06 — Stale cache / non-comparable runs
- **Severity/Priority:** Medium / P1 · **Status:** Mitigated by design (rendered prompt in cache key; prompt versions and dataset hash in metadata)
- **Solution:** dashboard warns when comparing runs with different dataset hashes or prompt versions.

#### RISK-EVAL-07 — Cost overrun
- **Severity/Priority:** Medium / P1 · **Status:** Anticipated
- **Solution:** pre-run call/token estimate, `MAX_RUN_COST_USD` soft limit, caching, run `dev` split first.

### Streamlit and deployment

#### RISK-UI-01 — Script reruns reload models or re-ingest uploads
- **Severity/Priority:** High / P1 · **Status:** Anticipated
- **Solution:** `st.cache_resource` for heavy objects; processed-file guard keyed by (name, sha256) in session state.

#### RISK-UI-02 — Session state lost on refresh; stale chunk list after delete
- **Severity/Priority:** Low / P3 · **Status:** Anticipated
- **Solution:** derive lists from registry on each render; keep only UI choices in session state.

#### RISK-UI-03 — Dashboard reads a partially written run
- **Severity/Priority:** Medium / P2 · **Status:** Mitigated by design (`summary.json` written last, atomically via temp-file rename)

#### RISK-DEP-01 — Hosted environment too small / ephemeral
- **Severity/Priority:** Medium / P2 · **Status:** Anticipated
- **Description:** PyTorch + model download may exceed free-tier RAM/disk; filesystem resets lose the index.
- **Solution:** CPU-only wheels, prebuilt small corpus, rebuild on start, or keep demo local-only (DEC-015).

#### RISK-DEP-02 — Secret leakage (commit, logs, run metadata)
- **Severity/Priority:** Critical / P0 · **Status:** Mitigated by design (`.gitignore`, redaction filter, no keys in artefacts)
- **Solution:** secret-scan step; review `metadata.json` schema; rotate keys if leaked.

#### RISK-DEP-03 — Licence incompatibility (PyMuPDF AGPL; corpus licences)
- **Severity/Priority:** Medium / P2 · **Status:** Anticipated
- **Solution:** see CONSTRAINTS §Legal; `pypdf` as permissive fallback behind `Loader` interface.

---

## 3. Failure Case Template (evaluation-discovered)

Software bugs (above) are distinct from **quality failures** found by evaluation. Quality failures go in `docs/FAILURE_ANALYSIS.md`, one entry per case, using exactly these fields (PRD FR-FA-02):

```
### FC-001 — <short title>      Category: <chunk boundary | ambiguous query | missing info | incorrect retrieval | irrelevant context | hallucination | incorrect citation | API failure>
Run: <run_id>   Question ID: <q-xxx>
1. Original question:
2. Expected result (answer + evidence):
3. Actual retrieved context (chunk_ids, ranks, short excerpts):
4. Actual generated answer:
5. Why the system failed (root-cause analysis):
6. Proposed improvement:
7. Verified experimentally? <No | Yes — run_id(s) and metric change, with n and caveats>
```
No case may be written from imagination; each must cite a stored run and question ID.
