# Write-up: RAG Answer Quality Lab

## Approach

I built the project stage by stage. First I wrote the design documents: scope, architecture, decisions and risks. Then I built the code in `src/`. The Streamlit app in `app/` is a thin layer over that code.

I kept each stage small and testable. The pipeline has clear parts: ingestion, chunking, embeddings, retrieval, generation and evaluation. Each part sits behind a simple interface. This lets me swap dense retrieval, BM25 and hybrid retrieval without touching the rest of the code.

I made the system work offline. Tests use a fake LLM and a hash embedder. They also use an in-memory MongoDB stand-in (`mongomock`). So the test suite runs with no API keys and no network.

I used a real LLM where it matters. Gemini calls are cached, so re-runs are cheap and repeatable. Keys stay in `.env` and never go into code or logs.

Later requests changed the project. I moved storage to MongoDB and kept Chroma for vectors. I added header buttons, fixed the upload refresh bug, and added a dark theme to both pages. For each change I added or ran tests, then ran `ruff` and `mypy`.

## What Didn't Work

- **Mistral generation.** I tried to get real answers from Mistral. The API returned HTTP 402 because the account has no billing budget. The code handles the error, but I could not get real Mistral answers.
- **Cloudflare quick tunnel.** I tried a quick public link for the app. DNS did not work in this environment, so I dropped the idea.
- **Dark theme check.** I fixed the low-contrast text with new CSS rules. The tests pass and the CSS is in place. But I did not view the result in a real browser. The user must refresh and check both pages.
- **SQLite stores.** The first version kept the document registry and the LLM cache in SQLite. After the move to MongoDB, the old SQLite files stay on disk but the app no longer uses them.

## What I'd Improve

1. **Judge calibration.** The LLM judge can be wrong or inconsistent. I would label at least 20 answers by hand and report the agreement rate. I would also try a different judge model from the generator.
2. **Bigger, cleaner corpus.** The sample corpus is small and synthetic. I would add 20–30 real documents with clear licences. I would check the extracted text of every file for bad columns or missing text.
3. **Real browser checks.** I would test the UI in a browser for both themes and small screens. A screenshot test would catch contrast and layout bugs before a user sees them.
4. **LLM fallback.** When one provider fails, as Mistral did, the app should try the next provider. The user should see a clear message about the switch.
5. **Embedder limit.** The MiniLM embedder cuts long chunks. I would measure the cut fraction for each chunk size. I would also try a longer-context embedder as a side test.
6. **Concurrent writers.** Chroma and the BM25 index are single-writer. I would make the app and the CLI take turns, or add a lock, so they cannot corrupt the index.
7. **Evaluation size.** With about 50 questions, small score gaps are noise. I would report counts and confidence intervals, and not claim small differences.

## Summary

The MVP is built and tested: ingestion, retrieval, generation, evaluation and the two-page UI. The main gaps are real provider runs, real browser checks and a larger evaluation set. I would fix those before publishing any quality numbers.
