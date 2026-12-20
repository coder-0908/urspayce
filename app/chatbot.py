"""RAG Chat page: upload, document list, ask, citations, retrieved chunks (FR-UI-01..02)."""

from __future__ import annotations

import hashlib
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app.components import (  # noqa: E402
    chat_metric_cards,
    citations_html,
    get_context,
    get_session_id,
    inject_theme,
    metadata_html,
    render_assistant_message,
    render_header,
    render_metric_cards,
    render_sidebar,
    render_user_message,
    retrieval_context_html,
    retrieval_details_html,
)
from src.config import ChunkConfig  # noqa: E402
from src.errors import LabError  # noqa: E402
from src.pipeline import RAGPipeline, default_pipeline_config  # noqa: E402


def render() -> None:
    inject_theme()
    ctx = get_context()
    settings = ctx.settings
    session_id = get_session_id(ctx)

    render_sidebar("chat", ctx)
    render_header(
        "RAG Answer Quality Lab",
        "A retrieval-augmented QA system with systematic evaluation and experimentation",
    )
    render_metric_cards(chat_metric_cards(ctx))

    left, right = st.columns([1.08, 0.92], gap="medium")

    with left:
        with st.container(key="chat_panel"):
            chat_tab, config_tab = st.tabs(["RAG Chat", "Configuration"], key="chat_tabs")

            with config_tab:
                st.markdown(
                    '<div class="section-title">Retrieval settings</div>'
                    '<div class="section-caption">Used for questions and document indexing.</div>',
                    unsafe_allow_html=True,
                )
                strategy = st.selectbox(
                    "Retrieval strategy", ["dense", "bm25", "hybrid"], index=0, key="cfg_strategy"
                )
                top_k = st.slider("Top-k", min_value=1, max_value=10, value=5, key="cfg_top_k")
                chunk_size = st.selectbox(
                    "Chunk size (tokens)", [300, 500, 800], index=1, key="cfg_chunk_size"
                )
                chunk_overlap = max(1, chunk_size // 10)
                st.caption(
                    f"Chunk overlap: {chunk_overlap} tokens · Embedder: `{settings.embedding_model}`"
                )
                if settings.embedding_model.lower() in {"hash", "offline-hash", "hashing"}:
                    st.info(
                        "Offline hash embedder is active. Answers come from the fake LLM "
                        "unless configured."
                    )

                st.markdown(
                    '<div class="section-title" style="margin-top:.8rem">Documents</div>'
                    '<div class="section-caption">Upload PDF, TXT, or Markdown files and index them.</div>',
                    unsafe_allow_html=True,
                )
                with st.form("upload_form", clear_on_submit=True):
                    uploaded = st.file_uploader(
                        "Upload PDF, TXT, or Markdown files",
                        type=["pdf", "txt", "md", "markdown"],
                        accept_multiple_files=True,
                        label_visibility="collapsed",
                    )
                    submitted = st.form_submit_button("Upload and index", width="stretch")
                if submitted and uploaded:
                    chunk_cfg = ChunkConfig(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
                    guard = st.session_state.setdefault("processed_uploads", set())
                    flash: list[tuple[str, str]] = []
                    for file in uploaded:
                        data = file.getvalue()
                        key = hashlib.sha256(data).hexdigest()
                        if key in guard:
                            flash.append(("info", f"{file.name}: already processed in this session"))
                            continue
                        try:
                            result = ctx.ingestion.ingest_bytes(
                                data, file.name, chunk_cfg, session_id=session_id
                            )
                            if result.status == "ok":
                                flash.append(
                                    (
                                        "success",
                                        f"{file.name}: indexed ({result.n_chunks} chunks, "
                                        f"{result.n_pages} pages)",
                                    )
                                )
                            elif result.status == "duplicate":
                                flash.append(("info", f"{file.name}: already indexed"))
                            else:
                                flash.append(("warning", f"{file.name}: {result.message}"))
                            guard.add(key)
                        except LabError as exc:
                            flash.append(("error", f"{file.name}: {type(exc).__name__}: {exc}"))
                            guard.add(key)
                    if flash:
                        st.session_state["upload_flash"] = flash
                        st.session_state["chat_tabs"] = "Configuration"
                        st.rerun()

                for level, message in st.session_state.pop("upload_flash", []):
                    getattr(st, level)(message)

                docs = ctx.registry.list_documents()
                if not docs:
                    st.caption(
                        "No documents indexed yet. Upload files above, or run "
                        "`python -m src.cli ingest --path data/raw_documents/sample_corpus`."
                    )
                else:
                    doc_rows = [
                        {
                            "doc_id": d.doc_id,
                            "filename": d.filename,
                            "type": d.source_type,
                            "pages": d.n_pages if d.n_pages is not None else "-",
                            "chars": d.n_chars,
                            "ingested_at": d.ingested_at,
                        }
                        for d in docs
                    ]
                    st.dataframe(doc_rows, width="stretch", hide_index=True)
                    with st.expander("Delete a document"):
                        labels = [f"{d.filename} ({d.doc_id})" for d in docs]
                        choice = st.selectbox("Document to delete", labels)
                        if st.button("Delete document"):
                            doc_id = docs[labels.index(choice)].doc_id
                            try:
                                ctx.ingestion.delete_document(doc_id)
                                st.session_state["upload_flash"] = [
                                    ("success", f"Deleted {doc_id}")
                                ]
                                st.session_state["chat_tabs"] = "Configuration"
                                st.rerun()
                            except LabError as exc:
                                st.error(f"Delete failed: {type(exc).__name__}: {exc}")

            with chat_tab:
                history = st.session_state.setdefault("chat_history", [])
                if not history:
                    st.markdown(
                        '<div class="chat-empty"><strong>Ask about your documents</strong>'
                        "Type a question below. Answers cite the retrieved chunks.</div>",
                        unsafe_allow_html=True,
                    )
                else:
                    for idx, item in enumerate(history):
                        render_user_message(item["question"], item.get("time", ""))
                        render_assistant_message(item["answer"], idx)

                with st.form("ask_form", clear_on_submit=True):
                    qcol, bcol = st.columns(
                        [6, 1.25], gap="small", vertical_alignment="bottom"
                    )
                    question = qcol.text_input(
                        "Ask a question",
                        placeholder="Ask a question about your documents...",
                        label_visibility="collapsed",
                    )
                    asked = bcol.form_submit_button(
                        "Send", icon=":material/send:", width="stretch"
                    )
                if asked and question.strip():
                    cfg = default_pipeline_config(
                        settings,
                        strategy=strategy,
                        top_k=top_k,
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                    )
                    try:
                        pipeline = RAGPipeline(cfg, ctx)
                        answer = pipeline.answer(question.strip(), session_id=session_id)
                        history.append(
                            {
                                "question": question.strip(),
                                "answer": answer,
                                "time": datetime.now().strftime("%I:%M %p").lstrip("0"),
                                "config": {
                                    "strategy": strategy,
                                    "top_k": top_k,
                                    "chunk_size": chunk_size,
                                    "embedding_model": settings.embedding_model,
                                },
                            }
                        )
                        st.rerun()
                    except LabError as exc:
                        st.error(f"{type(exc).__name__}: {exc}")
                    except ValueError as exc:
                        st.warning(str(exc))

    with right:
        with st.container(key="context_panel"):
            history = st.session_state.get("chat_history", [])
            latest = history[-1] if history else None
            answer = latest["answer"] if latest else None
            cfg = latest.get("config", {}) if latest else {}
            top_k = int(cfg.get("top_k", 5)) if cfg else 5
            strategy = str(cfg.get("strategy", "dense")) if cfg else "dense"

            context_tab, citations_tab, metadata_tab = st.tabs(
                ["Retrieved Context", "Citations", "Metadata"]
            )
            with context_tab:
                if answer is None:
                    st.markdown(
                        '<div class="empty-state"><strong>Retrieved context</strong>'
                        "Ask a question to see the chunks used to build the answer.</div>",
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        retrieval_context_html(answer, strategy, top_k),
                        unsafe_allow_html=True,
                    )
                    with st.expander("Retrieval Details", expanded=True):
                        st.markdown(
                            retrieval_details_html(answer, cfg, settings),
                            unsafe_allow_html=True,
                        )
            with citations_tab:
                if answer is None:
                    st.markdown(
                        '<div class="empty-state"><strong>Citations</strong>'
                        "Citation links will appear after the first answer.</div>",
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(citations_html(answer), unsafe_allow_html=True)
            with metadata_tab:
                if answer is None:
                    st.markdown(
                        '<div class="empty-state"><strong>Metadata</strong>'
                        "Model, retrieval, and timing details will appear here.</div>",
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        metadata_html(answer, cfg, settings),
                        unsafe_allow_html=True,
                    )


if __name__ == "__main__":
    st.set_page_config(
        page_title="RAG Answer Quality Lab", page_icon="📚", layout="wide"
    )
    render()
