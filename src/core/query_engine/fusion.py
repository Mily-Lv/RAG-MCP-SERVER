"""RRF（Reciprocal Rank Fusion）：将 dense 与 sparse 的排名列表合并为统一排名。"""

from __future__ import annotations

import logging
from typing import Any

from src.core.types import RetrievalResult

logger = logging.getLogger(__name__)


class RRFFusion:
    """RRF 融合：score(d) = Σ 1 / (k + rank(d))，rank 为 1-based。

    只用排名不用原始分数，因此无需归一化即可合并尺度差异很大的双路得分；
    分数相同时按 chunk_id 平局决胜，保证输出确定。k 越大，排名差异影响越小。
    """

    # 原论文推荐值
    DEFAULT_K = 60

    def __init__(self, k: int = DEFAULT_K) -> None:
        """k 为平滑常数，必须为正整数（常用 60 / 20 / 100）。"""
        if not isinstance(k, int) or k <= 0:
            raise ValueError(f"k must be a positive integer, got {k}")

        self.k = k
        logger.info(f"RRFFusion initialized with k={k}")

    def fuse(
        self,
        ranking_lists: list[list[RetrievalResult]],
        top_k: int | None = None,
        trace: Any | None = None,
    ) -> list[RetrievalResult]:
        """融合多个排名列表（通常为 [dense_results, sparse_results]）。

        参数:
            ranking_lists: 多个按相关度降序的结果列表。
            top_k: 返回上限，None 表示全部。
            trace: 可选 TraceContext。

        返回:
            按 RRF 分数降序的结果。score 字段为 RRF 分数而非原始检索分数；
            text 与 metadata 取自该 chunk 的首次出现。
        """
        if not ranking_lists:
            raise ValueError("ranking_lists cannot be empty")

        non_empty_lists = [lst for lst in ranking_lists if lst]

        if not non_empty_lists:
            logger.debug("All ranking lists are empty, returning empty result")
            return []

        logger.debug(
            f"Fusing {len(non_empty_lists)} ranking lists with "
            f"sizes {[len(lst) for lst in non_empty_lists]}"
        )

        rrf_scores: dict[str, float] = {}
        chunk_data: dict[str, RetrievalResult] = {}

        for list_idx, ranking_list in enumerate(non_empty_lists):
            for rank, result in enumerate(ranking_list, start=1):
                chunk_id = result.chunk_id

                rrf_contribution = 1.0 / (self.k + rank)

                if chunk_id not in rrf_scores:
                    rrf_scores[chunk_id] = 0.0
                    # 首次出现的 text / metadata 胜出
                    chunk_data[chunk_id] = result

                rrf_scores[chunk_id] += rrf_contribution

        logger.debug(f"Computed RRF scores for {len(rrf_scores)} unique chunks")

        fused_results = []
        for chunk_id, rrf_score in rrf_scores.items():
            original = chunk_data[chunk_id]
            fused_results.append(
                RetrievalResult(
                    chunk_id=chunk_id,
                    score=rrf_score,
                    text=original.text,
                    metadata=original.metadata.copy(),
                )
            )

        # 平局时按 chunk_id 排序，保证结果确定
        fused_results.sort(key=lambda r: (-r.score, r.chunk_id))

        if top_k is not None and top_k > 0:
            fused_results = fused_results[:top_k]

        logger.debug(
            f"Fusion complete: {len(fused_results)} results "
            f"(top_k={top_k if top_k else 'all'})"
        )

        return fused_results

    def fuse_with_weights(
        self,
        ranking_lists: list[list[RetrievalResult]],
        weights: list[float] | None = None,
        top_k: int | None = None,
        trace: Any | None = None,
    ) -> list[RetrievalResult]:
        """带权重的 RRF 融合：贡献为 weight * 1/(k + rank)。

        用于语义查询偏重 dense、关键词查询偏重 sparse 的场景。

        参数:
            ranking_lists: 多个结果列表。
            weights: 与 ranking_lists 等长的非负权重，None 时均匀。
            top_k: 返回上限，None 表示全部。
            trace: 可选 TraceContext。
        """
        if not ranking_lists:
            raise ValueError("ranking_lists cannot be empty")

        if weights is None:
            weights = [1.0] * len(ranking_lists)

        if len(weights) != len(ranking_lists):
            raise ValueError(
                f"weights length ({len(weights)}) must match "
                f"ranking_lists length ({len(ranking_lists)})"
            )

        for i, w in enumerate(weights):
            if not isinstance(w, (int, float)) or w < 0:
                raise ValueError(f"Weight at index {i} must be non-negative, got {w}")

        # 过滤空列表时需保持权重与列表对齐
        filtered = [
            (lst, w) for lst, w in zip(ranking_lists, weights) if lst
        ]

        if not filtered:
            logger.debug("All ranking lists are empty, returning empty result")
            return []

        non_empty_lists, filtered_weights = zip(*filtered)

        logger.debug(
            f"Fusing {len(non_empty_lists)} ranking lists with "
            f"weights={list(filtered_weights)}"
        )

        rrf_scores: dict[str, float] = {}
        chunk_data: dict[str, RetrievalResult] = {}

        for list_idx, (ranking_list, weight) in enumerate(zip(non_empty_lists, filtered_weights)):
            for rank, result in enumerate(ranking_list, start=1):
                chunk_id = result.chunk_id

                rrf_contribution = weight * (1.0 / (self.k + rank))

                if chunk_id not in rrf_scores:
                    rrf_scores[chunk_id] = 0.0
                    chunk_data[chunk_id] = result

                rrf_scores[chunk_id] += rrf_contribution

        fused_results = [
            RetrievalResult(
                chunk_id=chunk_id,
                score=rrf_score,
                text=chunk_data[chunk_id].text,
                metadata=chunk_data[chunk_id].metadata.copy(),
            )
            for chunk_id, rrf_score in rrf_scores.items()
        ]

        fused_results.sort(key=lambda r: (-r.score, r.chunk_id))

        if top_k is not None and top_k > 0:
            fused_results = fused_results[:top_k]

        return fused_results


def rrf_score(rank: int, k: int = RRFFusion.DEFAULT_K) -> float:
    """单个排名位置的 RRF 贡献：1 / (k + rank)，rank 为 1-based。"""
    if not isinstance(rank, int) or rank <= 0:
        raise ValueError(f"rank must be a positive integer, got {rank}")
    if not isinstance(k, int) or k <= 0:
        raise ValueError(f"k must be a positive integer, got {k}")

    return 1.0 / (k + rank)
