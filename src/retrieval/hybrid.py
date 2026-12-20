"""Hybrid retrieval with Reciprocal Rank Fusion (DEC-009, FLOW §3.3)."""

from __future__ import annotations

from src.models import Chunk, RetrievedChunk
from src.retrieval.base import Retriever


class HybridRetriever(Retriever):
    name = "hybrid"

    def __init__(
        self,
        dense: Retriever,
        sparse: Retriever,
        *,
        rrf_k: int = 60,
        pool: int = 30,
    ) -> None:
        if rrf_k <= 0:
            raise ValueError("rrf_k must be > 0")
        self.dense = dense
        self.sparse = sparse
        self.rrf_k = rrf_k
        self.pool = pool

    def retrieve(self, query: str, k: int) -> list[RetrievedChunk]:
        if k <= 0:
            return []
        pool = max(self.pool, k)
        dense_list = self.dense.retrieve(query, pool)
        sparse_list = self.sparse.retrieve(query, pool)

        fused: dict[str, Chunk] = {}
        rrf_scores: dict[str, float] = {}
        best_rank: dict[str, float] = {}
        components: dict[str, dict[str, float]] = {}
        for source, ranked in (("dense", dense_list), ("bm25", sparse_list)):
            for position, item in enumerate(ranked, start=1):
                cid = item.chunk.chunk_id
                rank = item.rank if item.rank > 0 else position
                fused[cid] = item.chunk
                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (self.rrf_k + rank)
                best_rank[cid] = min(best_rank.get(cid, float("inf")), float(rank))
                comp = components.setdefault(cid, {})
                comp[f"{source}_rank"] = float(rank)
                comp[f"{source}_score"] = float(item.score)
        ordered_ids = sorted(
            fused,
            key=lambda cid: (-rrf_scores[cid], best_rank[cid], cid),
        )
        results: list[RetrievedChunk] = []
        for rank, cid in enumerate(ordered_ids[:k], start=1):
            comp = components[cid]
            item_components = {
                "rrf_score": rrf_scores[cid],
                "dense_rank": comp.get("dense_rank", 0.0),
                "bm25_rank": comp.get("bm25_rank", 0.0),
                "dense_score": comp.get("dense_score", 0.0),
                "bm25_score": comp.get("bm25_score", 0.0),
            }
            results.append(
                RetrievedChunk(
                    chunk=fused[cid],
                    rank=rank,
                    score=rrf_scores[cid],
                    retriever=self.name,
                    components=item_components,
                )
            )
        return results
