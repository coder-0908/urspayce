"""Experiment report builder: tables and charts from stored runs only (FR-EXP-07)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from src.config import Paths
from src.errors import ConfigError

logger = logging.getLogger(__name__)


def _flatten_row(
    run_id: str, config: dict[str, Any], summary: dict[str, Any], metadata: dict[str, Any]
) -> dict[str, Any]:
    hit = summary.get("hit_rate") or {}
    doc = hit.get("doc") or {}
    chunk = hit.get("chunk") or {}
    faithfulness = summary.get("faithfulness") or {}
    abstention = summary.get("abstention") or {}
    latency = summary.get("latency") or {}
    tokens = summary.get("tokens") or {}
    return {
        "run_id": run_id,
        "name": config.get("name"),
        "chunk_size": config.get("chunk_size"),
        "chunk_overlap": config.get("chunk_overlap"),
        "strategy": config.get("strategy"),
        "top_k": config.get("top_k"),
        "reranker": config.get("reranker") or "",
        "hit_doc@3": doc.get("3"),
        "hit_doc@5": doc.get("5"),
        "hit_doc@10": doc.get("10"),
        "hit_chunk@3": chunk.get("3"),
        "hit_chunk@5": chunk.get("5"),
        "hit_chunk@10": chunk.get("10"),
        "faithfulness_mean": faithfulness.get("mean"),
        "faithfulness_n": faithfulness.get("n"),
        "abstention_accuracy": abstention.get("accuracy_on_unanswerable"),
        "over_abstention_rate": abstention.get("over_abstention_rate"),
        "latency_p50_s": (latency.get("generation") or {}).get("p50"),
        "latency_p95_s": (latency.get("generation") or {}).get("p95"),
        "tokens_gen_prompt": tokens.get("gen_prompt"),
        "tokens_gen_completion": tokens.get("gen_completion"),
        "tokens_judge_prompt": tokens.get("judge_prompt"),
        "tokens_judge_completion": tokens.get("judge_completion"),
        "estimated_cost_usd": summary.get("estimated_cost_usd"),
        "n_questions": summary.get("n_questions"),
        "n_errors": summary.get("n_errors"),
    }


class ReportBuilder:
    def __init__(self, paths: Paths) -> None:
        self.paths = paths

    def collect_rows(self, experiment: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        results_dir = self.paths.results
        if not results_dir.is_dir():
            return rows
        for run_dir in sorted(results_dir.iterdir()):
            if not run_dir.is_dir():
                continue
            for name in ("summary.json", "config.json", "metadata.json"):
                if not (run_dir / name).exists():
                    break
            else:
                try:
                    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
                    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
                    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                if metadata.get("experiment") != experiment:
                    continue
                rows.append(_flatten_row(run_dir.name, config, summary, metadata))
        return rows

    def build(self, experiment: str) -> Path:
        rows = self.collect_rows(experiment)
        if not rows:
            raise ConfigError(
                f"No complete runs found for experiment {experiment!r}. "
                "Run the experiment first: python -m src.cli experiment --config ..."
            )
        out_dir = self.paths.reports / experiment
        out_dir.mkdir(parents=True, exist_ok=True)

        # CSV and markdown tables via pandas (stdlib fallback if unavailable)
        try:
            import pandas as pd

            frame = pd.DataFrame(rows)
            frame.to_csv(out_dir / "comparison.csv", index=False)
            markdown = frame.to_markdown(index=False)
        except Exception:  # pandas or tabulate unavailable
            import csv

            with (out_dir / "comparison.csv").open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
            headers = list(rows[0].keys())
            lines = [
                "| " + " | ".join(headers) + " |",
                "| " + " | ".join("---" for _ in headers) + " |",
            ]
            for row in rows:
                lines.append("| " + " | ".join(str(row.get(h, "")) for h in headers) + " |")
            markdown = "\n".join(lines)
        (out_dir / "comparison.md").write_text(markdown + "\n", encoding="utf-8")

        chart_files: list[str] = []
        chart_files.extend(self._plotly_charts(rows, out_dir))
        (out_dir / "report.md").write_text(
            f"# Experiment report — {experiment}\n\n"
            f"Generated from {len(rows)} stored run(s).\n\n"
            f"{markdown}\n\n"
            + ("Charts: " + ", ".join(chart_files) if chart_files else "")
            + "\n",
            encoding="utf-8",
        )
        return out_dir

    def _plotly_charts(self, rows: list[dict[str, Any]], out_dir: Path) -> list[str]:
        try:
            import plotly.graph_objects as go
        except ImportError:
            return []
        labels = [str(r["name"] or r["run_id"]) for r in rows]
        written: list[str] = []
        fig = go.Figure(
            data=[
                go.Bar(name="Hit@5 (doc)", x=labels, y=[r["hit_doc@5"] for r in rows]),
                go.Bar(name="Hit@5 (chunk)", x=labels, y=[r["hit_chunk@5"] for r in rows]),
            ]
        )
        fig.update_layout(barmode="group", title="Retrieval Hit-Rate@5", yaxis_title="percent")
        hit_path = out_dir / "hit_rate.html"
        fig.write_html(str(hit_path), include_plotlyjs="cdn")
        written.append(hit_path.name)

        fig2 = go.Figure(
            data=[
                go.Bar(
                    x=labels,
                    y=[
                        (r["faithfulness_mean"] * 100 if r["faithfulness_mean"] is not None else None)
                        for r in rows
                    ],
                    name="Faithfulness ×100",
                )
            ]
        )
        fig2.update_layout(title="Answer faithfulness (mean score ×100)")
        faith_path = out_dir / "faithfulness.html"
        fig2.write_html(str(faith_path), include_plotlyjs="cdn")
        written.append(faith_path.name)

        fig3 = go.Figure(
            data=[
                go.Scatter(
                    x=[r["latency_p50_s"] for r in rows],
                    y=[r["hit_doc@5"] for r in rows],
                    mode="markers+text",
                    text=labels,
                    textposition="top center",
                )
            ]
        )
        fig3.update_layout(
            title="Latency vs quality", xaxis_title="generation p50 latency (s)", yaxis_title="Hit@5 (doc)"
        )
        lat_path = out_dir / "latency_vs_quality.html"
        fig3.write_html(str(lat_path), include_plotlyjs="cdn")
        written.append(lat_path.name)
        return written
