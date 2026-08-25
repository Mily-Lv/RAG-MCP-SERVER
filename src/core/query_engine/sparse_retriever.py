"""Sparse 检索路径：基于 BM25 倒排索引的关键词检索，与 dense 路径互补。"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from src.core.types import RetrievalResult

if TYPE_CHECKING:
    from src.core.settings import Settings
    from src.ingestion.storage.bm25_indexer import BM25Indexer
    from src.libs.vector_store.base_vector_store import BaseVectorStore

logger = logging.getLogger(__name__)


class SparseRetriever:
    """Sparse 检索器：BM25 取回 chunk_id 与分数，再从 vector store 补齐 text / metadata。

    bm25_indexer 与 vector_store 通过依赖注入传入；返回结构与 DenseRetriever 一致，
    便于后续 RRF fusion 直接合并。
    """

    def __init__(
        self,
        settings: Settings | None = None,
        bm25_indexer: BM25Indexer | None = None,
        vector_store: BaseVectorStore | None = None,
        default_top_k: int = 10,
        default_collection: str = "default",
    ) -> None:
        """注入依赖并确定默认 top_k 与默认 collection。

        参数:
            settings: 存在时从 settings.retrieval.sparse_top_k 读取默认 top_k。
            bm25_indexer: BM25 索引器，实际检索时必需。
            vector_store: 用于取回 text / metadata，实际检索时必需。
            default_top_k: settings 未提供时的兼容默认值。
            default_collection: 默认查询的索引集合名。
        """
        self.bm25_indexer = bm25_indexer
        self.vector_store = vector_store
        self.default_collection = default_collection

        self.default_top_k = default_top_k
        if settings is not None:
            retrieval_config = getattr(settings, 'retrieval', None)
            if retrieval_config is not None:
                self.default_top_k = getattr(
                    retrieval_config, 'sparse_top_k', default_top_k
                )

        logger.info(
            f"SparseRetriever initialized with default_top_k={self.default_top_k}, "
            f"default_collection='{self.default_collection}'"
        )

    def retrieve(
        self,
        keywords: list[str],
        top_k: int | None = None,
        collection: str | None = None,
        trace: Any | None = None,
    ) -> list[RetrievalResult]:
        """用 BM25 检索匹配给定 keywords 的 chunk。

        keywords 通常来自 QueryProcessor，必须与索引端使用同一套分词逻辑，
        否则查询词与索引词对不上，召回会静默变差。

        参数:
            keywords: 查询词列表。
            top_k: 返回上限，None 时用 default_top_k。
            collection: 要查询的 BM25 索引集合，None 时用 default_collection。
            trace: 可选 TraceContext。

        返回:
            按 BM25 分数降序的 RetrievalResult 列表；索引不存在时返回空列表。
        """
        self._validate_keywords(keywords)
        self._validate_dependencies()

        effective_top_k = top_k if top_k is not None else self.default_top_k
        effective_collection = collection if collection is not None else self.default_collection

        logger.debug(
            f"Retrieving for keywords={keywords[:5]}{'...' if len(keywords) > 5 else ''}, "
            f"top_k={effective_top_k}, collection='{effective_collection}'"
        )

        if not self._ensure_index_loaded(effective_collection):
            logger.warning(
                f"BM25 index for collection '{effective_collection}' not available. "
                "Returning empty results."
            )
            return []

        try:
            bm25_results = self.bm25_indexer.query(
                query_terms=keywords,
                top_k=effective_top_k,
                trace=trace,
            )
        except Exception as e:
            raise RuntimeError(
                f"Failed to query BM25 index: {e}. "
                "Check index availability and query terms."
            ) from e

        if not bm25_results:
            logger.debug("BM25 query returned no results")
            return []

        chunk_ids = [r["chunk_id"] for r in bm25_results]
        try:
            records = self.vector_store.get_by_ids(chunk_ids, trace=trace)
        except Exception as e:
            raise RuntimeError(
                f"Failed to fetch records from vector store: {e}. "
                "Check vector store configuration and data availability."
            ) from e

        results = self._merge_results(bm25_results, records)

        logger.debug(f"Retrieved {len(results)} results for keywords")
        return results

    def _validate_keywords(self, keywords: list[str]) -> None:
        """keywords 必须是非空列表；空字符串项保留，它们只是匹配不到而已。"""
        if not isinstance(keywords, list):
            raise ValueError(f"Keywords must be a list, got {type(keywords).__name__}")
        if not keywords:
            raise ValueError("Keywords list cannot be empty")

    def _validate_dependencies(self) -> None:
        """检索前确保 bm25_indexer 与 vector_store 已注入。"""
        if self.bm25_indexer is None:
            raise RuntimeError(
                "SparseRetriever requires a bm25_indexer. "
                "Provide one during initialization or via setter."
            )
        if self.vector_store is None:
            raise RuntimeError(
                "SparseRetriever requires a vector_store. "
                "Provide one during initialization or via setter."
            )

    def _ensure_index_loaded(self, collection: str) -> bool:
        """加载指定 collection 的 BM25 索引，返回是否可用。

        每次都从磁盘重载：索引可能已被其他进程（如 Dashboard 摄取）更新，
        而读一个 JSON 文件的开销相对整条查询可忽略。
        """
        try:
            loaded = self.bm25_indexer.load(collection=collection)
            return loaded
        except Exception as e:
            logger.warning(f"Failed to load BM25 index for collection '{collection}': {e}")
            return False

    def _merge_results(
        self,
        bm25_results: list[dict[str, Any]],
        records: list[dict[str, Any]],
    ) -> list[RetrievalResult]:
        """按 chunk_id 顺序把 BM25 分数与 vector store 的 text / metadata 合并。

        缺失记录或字段异常的单条跳过并告警，不中断整批检索。
        """
        results = []

        for bm25_result, record in zip(bm25_results, records):
            chunk_id = bm25_result["chunk_id"]
            score = bm25_result["score"]

            # Handle case where record was not found
            if not record:
                logger.warning(
                    f"No record found in vector store for chunk_id='{chunk_id}'. "
                    "Skipping this result."
                )
                continue

            # Validate record has expected fields
            text = record.get('text', '')
            metadata = record.get('metadata', {})

            try:
                result = RetrievalResult(
                    chunk_id=chunk_id,
                    score=float(score),
                    text=str(text),
                    metadata=metadata,
                )
                results.append(result)
            except (ValueError, TypeError) as e:
                logger.warning(
                    f"Failed to create RetrievalResult for chunk_id='{chunk_id}': {e}. "
                    "Skipping this result."
                )
                continue

        return results


def create_sparse_retriever(
    settings: Settings,
    bm25_indexer: BM25Indexer | None = None,
    vector_store: BaseVectorStore | None = None,
    index_dir: str = "data/db/bm25",
) -> SparseRetriever:
    """创建 SparseRetriever；未传入的依赖自动创建（BM25 索引目录默认 data/db/bm25）。"""
    # 延迟导入避开循环依赖
    if bm25_indexer is None:
        from src.ingestion.storage.bm25_indexer import BM25Indexer
        bm25_indexer = BM25Indexer(index_dir=index_dir)

    if vector_store is None:
        from src.libs.vector_store.vector_store_factory import VectorStoreFactory
        vector_store = VectorStoreFactory.create(settings)

    return SparseRetriever(
        settings=settings,
        bm25_indexer=bm25_indexer,
        vector_store=vector_store,
    )
