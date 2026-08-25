"""Tests for rank-change tracking in the fusion and rerank trace stages.

Covers:
- rank_map / annotate_rank_changes / rank_change_summary contracts
- HybridSearch records fusion rank deltas plus per-route ranks
- CoreReranker records rerank rank deltas against the fused input order
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest

from src.core.query_engine.rank_tracking import (
    annotate_rank_changes,
    rank_change_summary,
    rank_map,
)
from src.core.trace.trace_context import TraceContext
from src.core.types import RetrievalResult

# ── Helpers ──────────────────────────────────────────────────────────

def _result(chunk_id: str, score: float = 1.0) -> RetrievalResult:
    return RetrievalResult(
        chunk_id=chunk_id,
        text=f"text of {chunk_id}",
        score=score,
        metadata={"source_path": "doc.pdf"},
    )


def _snapshot(chunk_ids: list[str]) -> list[dict[str, Any]]:
    return [{"chunk_id": cid, "score": 1.0} for cid in chunk_ids]


# ── rank_map ─────────────────────────────────────────────────────────

class TestRankMap:
    """rank_map converts an ordered list into 1-based positions."""

    def test_ranks_are_one_based(self) -> None:
        assert rank_map([_result("a"), _result("b")]) == {"a": 1, "b": 2}

    def test_none_and_empty_yield_empty_map(self) -> None:
        assert rank_map(None) == {}
        assert rank_map([]) == {}

    def test_duplicate_chunk_id_keeps_best_position(self) -> None:
        ranks = rank_map([_result("a"), _result("b"), _result("a")])
        assert ranks["a"] == 1

    def test_entries_without_chunk_id_are_skipped(self) -> None:
        bogus = MagicMock(spec=[])  # no chunk_id attribute
        assert rank_map([bogus, _result("a")]) == {"a": 2}


# ── annotate_rank_changes ────────────────────────────────────────────

class TestAnnotateRankChanges:
    """annotate_rank_changes attaches rank / rank_before / rank_delta."""

    def test_promotion_yields_positive_delta(self) -> None:
        chunks = annotate_rank_changes(
            _snapshot(["c", "a"]),
            before_ranks={"a": 1, "b": 2, "c": 3},
        )
        # "c" went from rank 3 to rank 1 -> moved up by 2.
        assert chunks[0]["rank"] == 1
        assert chunks[0]["rank_before"] == 3
        assert chunks[0]["rank_delta"] == 2

    def test_demotion_yields_negative_delta(self) -> None:
        chunks = annotate_rank_changes(
            _snapshot(["c", "a"]),
            before_ranks={"a": 1, "b": 2, "c": 3},
        )
        # "a" went from rank 1 to rank 2 -> moved down by 1.
        assert chunks[1]["rank_delta"] == -1

    def test_unchanged_rank_yields_zero_delta(self) -> None:
        chunks = annotate_rank_changes(
            _snapshot(["a", "b"]),
            before_ranks={"a": 1, "b": 2},
        )
        assert [c["rank_delta"] for c in chunks] == [0, 0]

    def test_absent_chunk_reports_none_rather_than_fake_gain(self) -> None:
        chunks = annotate_rank_changes(
            _snapshot(["newcomer"]),
            before_ranks={"a": 1},
        )
        assert chunks[0]["rank_before"] is None
        assert chunks[0]["rank_delta"] is None

    def test_source_ranks_add_per_route_columns(self) -> None:
        chunks = annotate_rank_changes(
            _snapshot(["a"]),
            before_ranks={"a": 2},
            source_ranks={"dense": {"a": 5}, "sparse": {"a": 2}},
        )
        assert chunks[0]["dense_rank"] == 5
        assert chunks[0]["sparse_rank"] == 2

    def test_route_miss_is_none(self) -> None:
        chunks = annotate_rank_changes(
            _snapshot(["a"]),
            before_ranks={"a": 1},
            source_ranks={"dense": {"a": 1}, "sparse": {}},
        )
        assert chunks[0]["sparse_rank"] is None


# ── rank_change_summary ──────────────────────────────────────────────

class TestRankChangeSummary:
    """rank_change_summary aggregates movement across a stage."""

    def test_counts_and_extremes(self) -> None:
        chunks = annotate_rank_changes(
            _snapshot(["c", "a", "d"]),
            before_ranks={"a": 1, "b": 2, "c": 3},
        )
        summary = rank_change_summary(chunks, input_count=3)

        assert summary["moved_up"] == 1      # c: 3 -> 1
        assert summary["moved_down"] == 1    # a: 1 -> 2
        assert summary["unchanged"] == 0
        assert summary["new"] == 1           # d was not in the input
        assert summary["max_gain"] == 2
        assert summary["max_drop"] == -1

    def test_dropped_counts_candidates_that_did_not_survive(self) -> None:
        chunks = annotate_rank_changes(
            _snapshot(["a"]),
            before_ranks={"a": 1, "b": 2, "c": 3},
        )
        assert rank_change_summary(chunks, input_count=3)["dropped"] == 2

    def test_dropped_never_negative(self) -> None:
        chunks = annotate_rank_changes(_snapshot(["a", "b"]), before_ranks={"a": 1})
        assert rank_change_summary(chunks, input_count=1)["dropped"] == 0

    def test_empty_stage_is_all_zeros(self) -> None:
        summary = rank_change_summary([], input_count=0)
        assert summary["max_gain"] == 0
        assert summary["max_drop"] == 0
        assert summary["moved_up"] == 0


# ── Fusion stage integration ─────────────────────────────────────────

class TestFusionStageRankDelta:
    """HybridSearch's fusion stage records rank deltas in the trace."""

    @pytest.fixture()
    def fused_stage(self) -> dict[str, Any]:
        from src.core.query_engine.hybrid_search import HybridSearch

        dense = [_result("a", 0.9), _result("b", 0.8), _result("c", 0.7)]
        sparse = [_result("c", 5.0), _result("d", 4.0)]
        # RRF puts "c" first: it is the only chunk both routes returned.
        fused = [_result("c", 0.5), _result("a", 0.4), _result("d", 0.3)]

        search = HybridSearch.__new__(HybridSearch)
        search.fusion = MagicMock()
        search.fusion.fuse.return_value = fused

        trace = TraceContext(trace_id="t-fusion", trace_type="query")
        search._fuse_results(dense, sparse, top_k=3, trace=trace)

        stage = trace.get_stage_data("fusion")
        assert stage is not None
        return stage

    def test_summary_is_recorded(self, fused_stage: dict[str, Any]) -> None:
        assert "rank_changes" in fused_stage

    def test_chunk_promoted_by_both_routes_moves_up(
        self, fused_stage: dict[str, Any]
    ) -> None:
        top = fused_stage["chunks"][0]
        assert top["chunk_id"] == "c"
        # Best input rank for "c" was 1 (sparse); RRF also ranks it 1.
        assert top["rank_before"] == 1
        assert top["rank_delta"] == 0

    def test_per_route_ranks_are_recorded(self, fused_stage: dict[str, Any]) -> None:
        top = fused_stage["chunks"][0]
        assert top["dense_rank"] == 3
        assert top["sparse_rank"] == 1

    def test_chunk_from_single_route_keeps_its_route_rank(
        self, fused_stage: dict[str, Any]
    ) -> None:
        d = next(c for c in fused_stage["chunks"] if c["chunk_id"] == "d")
        assert d["dense_rank"] is None
        assert d["sparse_rank"] == 2

    def test_dropped_candidate_is_counted(self, fused_stage: dict[str, Any]) -> None:
        # Union of input candidates is {a,b,c,d}; only 3 survived.
        assert fused_stage["rank_changes"]["dropped"] == 1


# ── Rerank stage integration ─────────────────────────────────────────

class TestRerankStageRankDelta:
    """CoreReranker's rerank stage records rank deltas against fused order."""

    @pytest.fixture()
    def rerank_stage(self) -> dict[str, Any]:
        from src.core.query_engine.reranker import CoreReranker, RerankConfig

        fused_order = [_result("a", 0.9), _result("b", 0.8), _result("c", 0.7)]

        reranker = CoreReranker.__new__(CoreReranker)
        reranker.config = RerankConfig(enabled=True, top_k=3)
        reranker._reranker_type = "cross_encoder"

        backend = MagicMock()
        # Backend flips the order: "c" becomes best, "a" drops to last.
        # Candidates use "id" (not "chunk_id") — see _results_to_candidates.
        backend.rerank.return_value = [
            {"id": "c", "text": "text of c", "score": 0.99, "metadata": {}},
            {"id": "b", "text": "text of b", "score": 0.50, "metadata": {}},
            {"id": "a", "text": "text of a", "score": 0.10, "metadata": {}},
        ]
        reranker._reranker = backend

        trace = TraceContext(trace_id="t-rerank", trace_type="query")
        result = reranker.rerank(query="q", results=fused_order, top_k=3, trace=trace)
        assert result.used_fallback is False

        stage = trace.get_stage_data("rerank")
        assert stage is not None
        return stage

    def test_promoted_chunk_reports_gain(self, rerank_stage: dict[str, Any]) -> None:
        top = rerank_stage["chunks"][0]
        assert top["chunk_id"] == "c"
        assert top["rank_before"] == 3
        assert top["rank_delta"] == 2

    def test_demoted_chunk_reports_loss(self, rerank_stage: dict[str, Any]) -> None:
        last = rerank_stage["chunks"][-1]
        assert last["chunk_id"] == "a"
        assert last["rank_delta"] == -2

    def test_summary_reflects_the_flip(self, rerank_stage: dict[str, Any]) -> None:
        summary = rerank_stage["rank_changes"]
        assert summary["moved_up"] == 1
        assert summary["moved_down"] == 1
        assert summary["unchanged"] == 1
        assert summary["max_gain"] == 2
        assert summary["max_drop"] == -2

    def test_rerank_stage_carries_no_route_columns(
        self, rerank_stage: dict[str, Any]
    ) -> None:
        # Per-route ranks are a fusion-only concept.
        assert "dense_rank" not in rerank_stage["chunks"][0]
