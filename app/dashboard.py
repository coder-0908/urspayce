"""Evaluation Dashboard: read-only over stored run artefacts (FR-UI-03..04)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app.components import (  # noqa: E402
    CHAT_SVG,
    SHIELD_SVG,
    TARGET_SVG,
    get_context,
    inject_theme,
    load_runs,
    render_header,
    render_metric_cards,
    render_sidebar,
)


def render() -> None:
    inject_theme()
    ctx = get_context()
    render_sidebar("dashboard", ctx)
    render_header(
        "Evaluation Dashboard",
        "Inspect retrieval quality, faithfulness, and abstention across stored runs.",
    )
    runs = load_runs(str(ctx.paths.results))

    if not runs:
        with st.container(key="dashboard-panel"):
            st.markdown(
                '<div class="empty-state"><strong>No evaluation runs yet</strong>'
                "Run an evaluation with "
                "<code>python -m src.cli eval --config experiments/configs/baseline.toml</code>"
                "</div>",
                unsafe_allow_html=True,
            )
        return

    run_ids = [str(r["run_id"]) for r in runs]
    selected_id = st.selectbox("Select a run", run_ids)
    selected = next(r for r in runs if r["run_id"] == selected_id)
    summary = selected["summary"]
    config = selected["config"]
    metadata = selected["metadata"]
    assert isinstance(summary, dict)
    assert isinstance(config, dict)
    assert isinstance(metadata, dict)

    doc_hit = summary.get("hit_rate", {}).get("doc", {})
    chunk_hit = summary.get("hit_rate", {}).get("chunk", {})
    faith = summary.get("faithfulness", {})
    abst = summary.get("abstention", {})
    hit5 = doc_hit.get("5") if isinstance(doc_hit, dict) else None
    chunk5 = chunk_hit.get("5") if isinstance(chunk_hit, dict) else None
    faith_mean = faith.get("mean") if isinstance(faith, dict) else None
    abst_acc = abst.get("accuracy_on_unanswerable") if isinstance(abst, dict) else None
    render_metric_cards(
        [
            {
                "value": f"{float(hit5):.1f}%" if isinstance(hit5, int | float) else "—",
                "label": "Hit@5 (doc)",
                "tone": "purple",
                "icon": TARGET_SVG,
            },
            {
                "value": f"{float(chunk5):.1f}%" if isinstance(chunk5, int | float) else "—",
                "label": "Hit@5 (chunk)",
                "tone": "blue",
                "icon": CHAT_SVG,
            },
            {
                "value": f"{float(faith_mean):.2f}"
                if isinstance(faith_mean, int | float)
                else "—",
                "label": "Answer Faithfulness",
                "tone": "mint",
                "icon": SHIELD_SVG,
            },
            {
                "value": f"{float(abst_acc):.1f}%"
                if isinstance(abst_acc, int | float)
                else "—",
                "label": "Abstention Accuracy",
                "tone": "violet",
                "icon": SHIELD_SVG,
            },
        ]
    )

    with st.container(key="dashboard-panel"):
        st.markdown(
            f'<div class="section-title">Run: {selected_id}</div>'
            '<div class="section-caption">Stored evaluation metrics and failed-query explorer.</div>',
            unsafe_allow_html=True,
        )
        table_rows = [
            {k: v for k, v in row.items() if k not in ("summary", "config", "metadata", "path")}
            for row in runs
        ]
        st.dataframe(table_rows, width="stretch", hide_index=True)

        left, right = st.columns(2)
        with left:
            st.markdown("**Retrieval Hit-Rate**")
            hit_rows = [
                {"k": k, "doc %": doc_hit.get(k), "chunk %": chunk_hit.get(k)}
                for k in ("3", "5", "10")
            ]
            st.dataframe(hit_rows, width="stretch", hide_index=True)
        with right:
            st.markdown("**Run details**")
            lat = summary.get("latency", {})
            tok = summary.get("tokens", {})
            st.dataframe(
                [
                    {"Metric": "Strategy", "Value": config.get("strategy")},
                    {"Metric": "Top-k", "Value": config.get("top_k")},
                    {
                        "Metric": "Chunk size / overlap",
                        "Value": f"{config.get('chunk_size')} / {config.get('chunk_overlap')}",
                    },
                    {"Metric": "Reranker", "Value": config.get("reranker") or "none"},
                    {"Metric": "Questions", "Value": summary.get("n_questions")},
                    {"Metric": "Errors", "Value": summary.get("n_errors")},
                    {
                        "Metric": "Over-abstention rate %",
                        "Value": abst.get("over_abstention_rate"),
                    },
                    {
                        "Metric": "Generation p50 s",
                        "Value": (lat.get("generation") or {}).get("p50"),
                    },
                    {
                        "Metric": "Generation p95 s",
                        "Value": (lat.get("generation") or {}).get("p95"),
                    },
                    {
                        "Metric": "Estimated cost USD",
                        "Value": summary.get("estimated_cost_usd"),
                    },
                    {"Metric": "Tokens gen prompt", "Value": tok.get("gen_prompt")},
                    {"Metric": "Tokens judge prompt", "Value": tok.get("judge_prompt")},
                    {
                        "Metric": "Model",
                        "Value": (metadata.get("generator") or {}).get("model"),
                    },
                ],
                width="stretch",
                hide_index=True,
            )

        try:
            import plotly.graph_objects as go

            labels = [str(r["run_id"]) for r in runs]
            fig = go.Figure(
                data=[
                    go.Bar(
                        name="Hit@5 doc",
                        x=labels,
                        y=[
                            (r["summary"].get("hit_rate") or {}).get("doc", {}).get("5")
                            for r in runs
                        ],
                    ),
                    go.Bar(
                        name="Hit@5 chunk",
                        x=labels,
                        y=[
                            (r["summary"].get("hit_rate") or {}).get("chunk", {}).get("5")
                            for r in runs
                        ],
                    ),
                ]
            )
            fig.update_layout(barmode="group", title="Run comparison — Hit-Rate@5")
            st.plotly_chart(fig, width="stretch")
        except ImportError:
            st.caption("Plotly is not installed; charts are skipped.")

        st.subheader("Failed-query explorer")
        queries_path = Path(str(selected["path"])) / "queries.jsonl"
        records: list[dict] = []
        if queries_path.exists():
            for line in queries_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue

        failure_filters = {
            "All failed queries": lambda r: (
                r.get("error") is not None
                or (r.get("answerable") and not r.get("doc_hit", {}).get("10", True))
                or (
                    r.get("faithfulness", {}).get("score") is not None
                    and r["faithfulness"]["score"] < 1.0
                )
                or r.get("abstention_outcome") in ("over_abstain", "wrong_answer")
                or bool((r.get("answer") or {}).get("invalid_citations"))
            ),
            "Retrieval miss (doc not in top-10)": lambda r: (
                r.get("answerable") and not r.get("doc_hit", {}).get("10", True)
            ),
            "Unfaithful (score < 1.0)": lambda r: (
                r.get("faithfulness", {}).get("score") is not None
                and r["faithfulness"]["score"] < 1.0
            ),
            "Wrong / over abstention": lambda r: r.get("abstention_outcome")
            in ("over_abstain", "wrong_answer"),
            "Invalid citation": lambda r: bool(
                (r.get("answer") or {}).get("invalid_citations")
            ),
            "API / processing error": lambda r: r.get("error") is not None,
        }
        filter_name = st.selectbox("Filter", list(failure_filters))
        failed = [r for r in records if failure_filters[filter_name](r)]
        if not failed:
            st.success("No matching failed queries for this filter.")
        else:
            st.caption(f"{len(failed)} matching record(s)")
            for record in failed:
                answer = record.get("answer") or {}
                hits = record.get("doc_hit") or {}
                with st.expander(
                    f"{record.get('question_id')} · {record.get('category')} · "
                    f"{record.get('abstention_outcome') or 'error'}"
                ):
                    st.markdown(f"**Question:** {record.get('question', '')}")
                    st.markdown(f"**Answer:** {answer.get('text', '(no answer)')}")
                    st.markdown(
                        f"doc_hit@10={hits.get('10')} · faithfulness="
                        f"{(record.get('faithfulness') or {}).get('score')} · "
                        f"invalid_citations={answer.get('invalid_citations')}"
                    )
                    if record.get("error"):
                        st.error(
                            f"{record['error'].get('stage')}: {record['error'].get('type')}: "
                            f"{record['error'].get('message')}"
                        )
                    if record.get("judge_error"):
                        st.warning(f"Judge error: {record['judge_error'].get('type')}")
                    ranking = record.get("ranking") or []
                    if ranking:
                        st.dataframe(
                            [
                                {
                                    "rank": item.get("rank"),
                                    "chunk_id": item.get("chunk_id"),
                                    "filename": item.get("filename"),
                                    "score": item.get("score"),
                                }
                                for item in ranking
                            ],
                            width="stretch",
                            hide_index=True,
                        )


if __name__ == "__main__":
    st.set_page_config(
        page_title="RAG Answer Quality Lab", page_icon="📚", layout="wide"
    )
    render()
