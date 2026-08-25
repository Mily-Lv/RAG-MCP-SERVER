"""混合检索引擎：编排 query 预处理、dense + sparse 双路召回与 RRF fusion。"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from src.core.query_engine.rank_tracking import (
    annotate_rank_changes,
    rank_change_summary,
    rank_map,
)
from src.core.types import ProcessedQuery, RetrievalResult

if TYPE_CHECKING:
    from src.core.query_engine.dense_retriever import DenseRetriever
    from src.core.query_engine.fusion import RRFFusion
    from src.core.query_engine.query_processor import QueryProcessor
    from src.core.query_engine.sparse_retriever import SparseRetriever
    from src.core.settings import Settings

logger = logging.getLogger(__name__)


def _snapshot_results(
    results: list[RetrievalResult] | None,
) -> list[dict[str, Any]]:
    """把检索结果转成可序列化的 trace 快照（chunk_id / score / text / source）。"""
    if not results:
        return []
    return [
        {
            "chunk_id": r.chunk_id,
            "score": round(r.score, 4),
            "text": r.text or "",
            "source": r.metadata.get("source_path", r.metadata.get("source", "")),
        }
        for r in results
    ]


@dataclass
class HybridSearchConfig:
    """HybridSearch 的配置项。"""
    dense_top_k: int = 20
    sparse_top_k: int = 20
    fusion_top_k: int = 10
    enable_dense: bool = True
    enable_sparse: bool = True
    parallel_retrieval: bool = True
    metadata_filter_post: bool = True


@dataclass
class HybridSearchResult:
    """一次混合检索的完整结果，含双路中间结果与错误信息，便于排查。"""
    results: list[RetrievalResult] = field(default_factory=list)
    dense_results: list[RetrievalResult] | None = None
    sparse_results: list[RetrievalResult] | None = None
    dense_error: str | None = None
    sparse_error: str | None = None
    used_fallback: bool = False
    processed_query: ProcessedQuery | None = None


class HybridSearch:
    """混合检索引擎：query 预处理 -> dense / sparse 双路召回 -> RRF fusion -> 过滤。

    双路可并发执行；单路失败时降级为另一路的结果，两路都失败才抛错。
    各组件均通过构造函数注入，便于替换与测试。
    """

    def __init__(
        self,
        settings: Settings | None = None,
        query_processor: QueryProcessor | None = None,
        dense_retriever: DenseRetriever | None = None,
        sparse_retriever: SparseRetriever | None = None,
        fusion: RRFFusion | None = None,
        config: HybridSearchConfig | None = None,
    ) -> None:
        """注入各组件并确定配置。

        dense_retriever 与 sparse_retriever 至少要有一个，检索才能工作；
        其中一个不可用或失败时会自动降级为另一路。

        参数:
            settings: 用于提取配置的应用设置。
            query_processor: query 预处理器。
            dense_retriever: dense 检索器。
            sparse_retriever: sparse 检索器。
            fusion: RRF 融合器。
            config: 可选配置，未提供时从 settings 提取。
        """
        self.query_processor = query_processor
        self.dense_retriever = dense_retriever
        self.sparse_retriever = sparse_retriever
        self.fusion = fusion

        self.config = config or self._extract_config(settings)

        logger.info(
            f"HybridSearch initialized: dense={self.dense_retriever is not None}, "
            f"sparse={self.sparse_retriever is not None}, "
            f"config={self.config}"
        )

    def _extract_config(self, settings: Settings | None) -> HybridSearchConfig:
        """从 settings.retrieval 提取配置，缺失时用默认值。"""
        if settings is None:
            return HybridSearchConfig()

        retrieval_config = getattr(settings, 'retrieval', None)
        if retrieval_config is None:
            return HybridSearchConfig()

        return HybridSearchConfig(
            dense_top_k=getattr(retrieval_config, 'dense_top_k', 20),
            sparse_top_k=getattr(retrieval_config, 'sparse_top_k', 20),
            fusion_top_k=getattr(retrieval_config, 'fusion_top_k', 10),
            enable_dense=getattr(retrieval_config, 'enable_dense', True),
            enable_sparse=getattr(retrieval_config, 'enable_sparse', True),
            parallel_retrieval=True,
            metadata_filter_post=True,
        )

    def search(
        self,
        query: str,
        top_k: int | None = None,
        filters: dict[str, Any] | None = None,
        trace: Any | None = None,
        return_details: bool = False,
    ) -> list[RetrievalResult] | HybridSearchResult:
        """执行 dense + sparse 混合检索。

        参数:
            query: 查询字符串，不能为空。
            top_k: 返回上限，None 时用 config.fusion_top_k。
            filters: 可选的 metadata 过滤条件。
            trace: 可选 TraceContext。
            return_details: 为真时返回含双路中间结果的 HybridSearchResult。

        返回:
            按相关度排序的结果列表，或 HybridSearchResult。
            两路都失败时抛 RuntimeError；单路失败则降级为另一路。
        """
        if not query or not query.strip():
            raise ValueError("Query cannot be empty or whitespace-only")

        effective_top_k = top_k if top_k is not None else self.config.fusion_top_k

        logger.debug(f"HybridSearch: query='{query[:50]}...', top_k={effective_top_k}")

        _t0 = time.monotonic()
        processed_query = self._process_query(query)
        _elapsed = (time.monotonic() - _t0) * 1000.0
        if trace is not None:
            trace.record_stage("query_processing", {
                "method": "query_processor",
                "original_query": query,
                "keywords": processed_query.keywords,
            }, elapsed_ms=_elapsed)

        merged_filters = self._merge_filters(processed_query.filters, filters)

        dense_results, sparse_results, dense_error, sparse_error = self._run_retrievals(
            processed_query=processed_query,
            filters=merged_filters,
            trace=trace,
        )

        used_fallback = False
        if dense_error and sparse_error:
            # 两路都失败才报错
            raise RuntimeError(
                f"Both retrieval paths failed. "
                f"Dense error: {dense_error}. Sparse error: {sparse_error}"
            )
        elif dense_error:
            # dense 失败：降级为纯 sparse
            logger.warning(f"Dense retrieval failed, using sparse only: {dense_error}")
            used_fallback = True
            fused_results = sparse_results or []
        elif sparse_error:
            # sparse 失败：降级为纯 dense
            logger.warning(f"Sparse retrieval failed, using dense only: {sparse_error}")
            used_fallback = True
            fused_results = dense_results or []
        elif not dense_results and not sparse_results:
            fused_results = []
        else:
            fused_results = self._fuse_results(
                dense_results=dense_results or [],
                sparse_results=sparse_results or [],
                top_k=effective_top_k,
                trace=trace,
            )

        if merged_filters and self.config.metadata_filter_post:
            fused_results = self._apply_metadata_filters(fused_results, merged_filters)

        final_results = fused_results[:effective_top_k]

        logger.debug(f"HybridSearch: returning {len(final_results)} results")

        if return_details:
            return HybridSearchResult(
                results=final_results,
                dense_results=dense_results,
                sparse_results=sparse_results,
                dense_error=dense_error,
                sparse_error=sparse_error,
                used_fallback=used_fallback,
                processed_query=processed_query,
            )

        return final_results

    def _process_query(self, query: str) -> ProcessedQuery:
        """用 QueryProcessor 处理原始 query；未配置时退化为按空白切分。"""
        if self.query_processor is None:
            logger.warning("No QueryProcessor configured, using basic tokenization")
            keywords = query.split()
            return ProcessedQuery(
                original_query=query,
                keywords=keywords,
                filters={},
            )

        return self.query_processor.process(query)

    def _merge_filters(
        self,
        query_filters: dict[str, Any],
        explicit_filters: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """合并 query 中解析出的过滤条件与显式传入的过滤条件，后者优先。"""
        merged = query_filters.copy() if query_filters else {}
        if explicit_filters:
            merged.update(explicit_filters)
        return merged

    def _run_retrievals(
        self,
        processed_query: ProcessedQuery,
        filters: dict[str, Any] | None,
        trace: Any | None,
    ) -> tuple[
        list[RetrievalResult] | None,
        list[RetrievalResult] | None,
        str | None,
        str | None,
    ]:
        """跑 dense 与 sparse 两路检索。

        parallel_retrieval 为真且两路都启用时并发执行，否则顺序执行。

        返回:
            (dense_results, sparse_results, dense_error, sparse_error)。
        """
        dense_results: list[RetrievalResult] | None = None
        sparse_results: list[RetrievalResult] | None = None
        dense_error: str | None = None
        sparse_error: str | None = None

        run_dense = (
            self.config.enable_dense
            and self.dense_retriever is not None
        )
        run_sparse = (
            self.config.enable_sparse
            and self.sparse_retriever is not None
            and processed_query.keywords  # 没有 keywords 时 sparse 无从检索
        )

        if not run_dense and not run_sparse:
            if self.dense_retriever is None and self.sparse_retriever is None:
                dense_error = "No retriever configured"
                sparse_error = "No retriever configured"
            return dense_results, sparse_results, dense_error, sparse_error

        if self.config.parallel_retrieval and run_dense and run_sparse:
            dense_results, sparse_results, dense_error, sparse_error = (
                self._run_parallel_retrievals(processed_query, filters, trace)
            )
        else:
            if run_dense:
                dense_results, dense_error = self._run_dense_retrieval(
                    processed_query.original_query, filters, trace
                )

            if run_sparse:
                sparse_results, sparse_error = self._run_sparse_retrieval(
                    processed_query.keywords, filters, trace
                )

        return dense_results, sparse_results, dense_error, sparse_error

    def _run_parallel_retrievals(
        self,
        processed_query: ProcessedQuery,
        filters: dict[str, Any] | None,
        trace: Any | None,
    ) -> tuple[
        list[RetrievalResult] | None,
        list[RetrievalResult] | None,
        str | None,
        str | None,
    ]:
        """用 ThreadPoolExecutor 并发跑两路检索，单路异常只记为该路的 error。"""
        dense_results: list[RetrievalResult] | None = None
        sparse_results: list[RetrievalResult] | None = None
        dense_error: str | None = None
        sparse_error: str | None = None

        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = {}

            futures['dense'] = executor.submit(
                self._run_dense_retrieval,
                processed_query.original_query,
                filters,
                trace,
            )

            futures['sparse'] = executor.submit(
                self._run_sparse_retrieval,
                processed_query.keywords,
                filters,
                trace,
            )

            for name, future in futures.items():
                try:
                    results, error = future.result(timeout=30)
                    if name == 'dense':
                        dense_results = results
                        dense_error = error
                    else:
                        sparse_results = results
                        sparse_error = error
                except Exception as e:
                    error_msg = f"{name} retrieval failed with exception: {e}"
                    logger.error(error_msg)
                    if name == 'dense':
                        dense_error = error_msg
                    else:
                        sparse_error = error_msg

        return dense_results, sparse_results, dense_error, sparse_error

    def _run_dense_retrieval(
        self,
        query: str,
        filters: dict[str, Any] | None,
        trace: Any | None,
    ) -> tuple[list[RetrievalResult] | None, str | None]:
        """执行 dense 检索，返回 (results, error)；失败时 results 为 None。"""
        if self.dense_retriever is None:
            return None, "Dense retriever not configured"

        try:
            _t0 = time.monotonic()
            results = self.dense_retriever.retrieve(
                query=query,
                top_k=self.config.dense_top_k,
                filters=filters,
                trace=trace,
            )
            _elapsed = (time.monotonic() - _t0) * 1000.0
            if trace is not None:
                trace.record_stage("dense_retrieval", {
                    "method": "dense",
                    "provider": getattr(self.dense_retriever, 'provider_name', 'unknown'),
                    "top_k": self.config.dense_top_k,
                    "result_count": len(results) if results else 0,
                    "chunks": _snapshot_results(results),
                }, elapsed_ms=_elapsed)
            return results, None
        except Exception as e:
            error_msg = f"Dense retrieval error: {e}"
            logger.error(error_msg)
            if trace is not None:
                trace.record_stage("dense_retrieval", {
                    "method": "dense",
                    "error": error_msg,
                    "result_count": 0,
                })
            return None, error_msg

    def _run_sparse_retrieval(
        self,
        keywords: list[str],
        filters: dict[str, Any] | None,
        trace: Any | None,
    ) -> tuple[list[RetrievalResult] | None, str | None]:
        """执行 sparse 检索，返回 (results, error)；失败时 results 为 None。"""
        if self.sparse_retriever is None:
            return None, "Sparse retriever not configured"

        if not keywords:
            return [], None  # No keywords, return empty (not an error)

        try:
            # collection 过滤条件决定查哪个 BM25 索引
            collection = filters.get('collection') if filters else None

            _t0 = time.monotonic()
            results = self.sparse_retriever.retrieve(
                keywords=keywords,
                top_k=self.config.sparse_top_k,
                collection=collection,
                trace=trace,
            )
            _elapsed = (time.monotonic() - _t0) * 1000.0
            if trace is not None:
                trace.record_stage("sparse_retrieval", {
                    "method": "bm25",
                    "keyword_count": len(keywords),
                    "top_k": self.config.sparse_top_k,
                    "result_count": len(results) if results else 0,
                    "chunks": _snapshot_results(results),
                }, elapsed_ms=_elapsed)
            return results, None
        except Exception as e:
            error_msg = f"Sparse retrieval error: {e}"
            logger.error(error_msg)
            return None, error_msg

    def _fuse_results(
        self,
        dense_results: list[RetrievalResult],
        sparse_results: list[RetrievalResult],
        top_k: int,
        trace: Any | None,
    ) -> list[RetrievalResult]:
        """用 RRF 融合 dense 与 sparse 结果，并记录 fusion 阶段的排名变化。"""
        if self.fusion is None:
            # 兜底：没有 fusion 时退化为交错合并
            logger.warning("No fusion configured, using simple interleave")
            return self._interleave_results(dense_results, sparse_results, top_k)

        ranking_lists = []
        if dense_results:
            ranking_lists.append(dense_results)
        if sparse_results:
            ranking_lists.append(sparse_results)

        if not ranking_lists:
            return []

        if len(ranking_lists) == 1:
            # 只有一路有结果，无需融合
            return ranking_lists[0][:top_k]

        _t0 = time.monotonic()
        fused = self.fusion.fuse(
            ranking_lists=ranking_lists,
            top_k=top_k,
            trace=trace,
        )
        _elapsed = (time.monotonic() - _t0) * 1000.0
        if trace is not None:
            # rank_before 取该 chunk 在双路中的最优排名，因此 rank_delta 回答
            # "RRF 是否把它提升到了单路召回之上"；同时记录分路排名显示由哪条路召回。
            dense_ranks = rank_map(dense_results)
            sparse_ranks = rank_map(sparse_results)
            best_input_ranks: dict[str, int] = {}
            for ranks in (dense_ranks, sparse_ranks):
                for chunk_id, rank in ranks.items():
                    previous = best_input_ranks.get(chunk_id)
                    if previous is None or rank < previous:
                        best_input_ranks[chunk_id] = rank

            chunks = annotate_rank_changes(
                _snapshot_results(fused),
                before_ranks=best_input_ranks,
                source_ranks={"dense": dense_ranks, "sparse": sparse_ranks},
            )
            trace.record_stage("fusion", {
                "method": "rrf",
                "input_lists": len(ranking_lists),
                "top_k": top_k,
                "result_count": len(fused),
                "chunks": chunks,
                "rank_changes": rank_change_summary(
                    chunks, input_count=len(best_input_ranks)
                ),
            }, elapsed_ms=_elapsed)
        return fused

    def _interleave_results(
        self,
        dense_results: list[RetrievalResult],
        sparse_results: list[RetrievalResult],
        top_k: int,
    ) -> list[RetrievalResult]:
        """未配置 fusion 时的兜底：dense / sparse 交错取值并按 chunk_id 去重。"""
        seen_ids = set()
        interleaved = []

        d_idx, s_idx = 0, 0
        while len(interleaved) < top_k and (d_idx < len(dense_results) or s_idx < len(sparse_results)):
            if d_idx < len(dense_results):
                r = dense_results[d_idx]
                d_idx += 1
                if r.chunk_id not in seen_ids:
                    seen_ids.add(r.chunk_id)
                    interleaved.append(r)

            if len(interleaved) >= top_k:
                break

            if s_idx < len(sparse_results):
                r = sparse_results[s_idx]
                s_idx += 1
                if r.chunk_id not in seen_ids:
                    seen_ids.add(r.chunk_id)
                    interleaved.append(r)

        return interleaved

    def _apply_metadata_filters(
        self,
        results: list[RetrievalResult],
        filters: dict[str, Any],
    ) -> list[RetrievalResult]:
        """对结果应用 metadata 过滤（fusion 之后）。

        兜底机制：底层存储不完全支持过滤语法时，在这里补做一次。
        """
        if not filters:
            return results

        filtered = []
        for result in results:
            if self._matches_filters(result.metadata, filters):
                filtered.append(result)

        return filtered

    def _matches_filters(
        self,
        metadata: dict[str, Any],
        filters: dict[str, Any],
    ) -> bool:
        """metadata 是否满足全部过滤条件。"""
        for key, value in filters.items():
            if key == "collection":
                # collection 可能落在两个不同的 metadata 键上
                meta_collection = (
                    metadata.get("collection")
                    or metadata.get("source_collection")
                )
                if meta_collection != value:
                    return False
            elif key == "doc_type":
                if metadata.get("doc_type") != value:
                    return False
            elif key == "tags":
                # tags 是列表，取交集判断
                meta_tags = metadata.get("tags", [])
                if not isinstance(value, list):
                    value = [value]
                if not set(meta_tags) & set(value):
                    return False
            elif key == "source_path":
                # 路径按包含匹配
                source = metadata.get("source_path", "")
                if value not in source:
                    return False
            else:
                # 其余键按精确相等匹配
                if metadata.get(key) != value:
                    return False

        return True


def create_hybrid_search(
    settings: Settings | None = None,
    query_processor: QueryProcessor | None = None,
    dense_retriever: DenseRetriever | None = None,
    sparse_retriever: SparseRetriever | None = None,
    fusion: RRFFusion | None = None,
) -> HybridSearch:
    """创建 HybridSearch；fusion 为 None 时按 settings.retrieval.rrf_k 建默认 RRFFusion。"""
    if fusion is None:
        from src.core.query_engine.fusion import RRFFusion
        rrf_k = 60
        if settings is not None:
            retrieval_config = getattr(settings, 'retrieval', None)
            if retrieval_config is not None:
                rrf_k = getattr(retrieval_config, 'rrf_k', 60)
        fusion = RRFFusion(k=rrf_k)

    return HybridSearch(
        settings=settings,
        query_processor=query_processor,
        dense_retriever=dense_retriever,
        sparse_retriever=sparse_retriever,
        fusion=fusion,
    )
