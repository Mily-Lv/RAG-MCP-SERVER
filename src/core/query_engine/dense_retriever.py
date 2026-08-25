"""Dense 检索路径：将 query 向量化后在 vector store 中做语义相似搜索。"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from src.core.types import RetrievalResult

if TYPE_CHECKING:
    from src.core.settings import Settings
    from src.libs.embedding.base_embedding import BaseEmbedding
    from src.libs.vector_store.base_vector_store import BaseVectorStore

logger = logging.getLogger(__name__)


class DenseRetriever:
    """Dense 检索器：embed query -> 向量相似搜索 -> RetrievalResult。

    embedding_client 与 vector_store 通过依赖注入传入，便于替换 provider 与测试。
    """

    def __init__(
        self,
        settings: Settings | None = None,
        embedding_client: BaseEmbedding | None = None,
        vector_store: BaseVectorStore | None = None,
        default_top_k: int = 10,
    ) -> None:
        """注入依赖并确定默认 top_k。

        参数:
            settings: 存在时从 settings.retrieval.dense_top_k 读取默认 top_k。
            embedding_client: query 向量化客户端，实际检索时必需。
            vector_store: 相似搜索后端，实际检索时必需。
            default_top_k: settings 未提供时的兼容默认值。
        """
        self.embedding_client = embedding_client
        self.vector_store = vector_store

        self.default_top_k = default_top_k
        if settings is not None:
            retrieval_config = getattr(settings, 'retrieval', None)
            if retrieval_config is not None:
                self.default_top_k = getattr(
                    retrieval_config, 'dense_top_k', default_top_k
                )

        logger.info(
            f"DenseRetriever initialized with default_top_k={self.default_top_k}"
        )

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        filters: dict[str, Any] | None = None,
        trace: Any | None = None,
    ) -> list[RetrievalResult]:
        """检索与 query 语义相似的 chunk。

        参数:
            query: 查询字符串，不能为空。
            top_k: 返回上限，None 时用 default_top_k。
            filters: 可选的 metadata 过滤条件。
            trace: 可选 TraceContext。

        返回:
            按相似度降序的 RetrievalResult 列表。
        """
        self._validate_query(query)
        self._validate_dependencies()

        effective_top_k = top_k if top_k is not None else self.default_top_k

        logger.debug(f"Retrieving for query='{query[:50]}...', top_k={effective_top_k}")

        try:
            query_vectors = self.embedding_client.embed([query], trace=trace)
            query_vector = query_vectors[0]
        except Exception as e:
            raise RuntimeError(
                f"Failed to embed query: {e}. "
                "Check embedding client configuration and connectivity."
            ) from e

        try:
            raw_results = self.vector_store.query(
                vector=query_vector,
                top_k=effective_top_k,
                filters=filters,
                trace=trace,
            )
        except Exception as e:
            raise RuntimeError(
                f"Failed to query vector store: {e}. "
                "Check vector store configuration and data availability."
            ) from e

        results = self._transform_results(raw_results)

        logger.debug(f"Retrieved {len(results)} results for query")
        return results

    def _validate_query(self, query: str) -> None:
        """query 必须是非空字符串。"""
        if not isinstance(query, str):
            raise ValueError(
                f"Query must be a string, got {type(query).__name__}"
            )
        if not query.strip():
            raise ValueError("Query cannot be empty or whitespace-only")

    def _validate_dependencies(self) -> None:
        """检索前确保 embedding_client 与 vector_store 已注入。"""
        if self.embedding_client is None:
            raise RuntimeError(
                "DenseRetriever requires an embedding_client. "
                "Provide one during initialization or via setter."
            )
        if self.vector_store is None:
            raise RuntimeError(
                "DenseRetriever requires a vector_store. "
                "Provide one during initialization or via setter."
            )

    def _transform_results(
        self,
        raw_results: list[dict[str, Any]],
    ) -> list[RetrievalResult]:
        """把 vector store 的原始结果转为 RetrievalResult。

        单条结果字段异常时跳过并告警，不中断整批检索。
        """
        results = []
        for raw in raw_results:
            try:
                result = RetrievalResult(
                    chunk_id=str(raw.get('id', '')),
                    score=float(raw.get('score', 0.0)),
                    text=str(raw.get('text', '')),
                    metadata=raw.get('metadata', {}),
                )
                results.append(result)
            except (ValueError, TypeError) as e:
                logger.warning(
                    f"Failed to transform result {raw.get('id', 'unknown')}: {e}. "
                    "Skipping this result."
                )
                continue

        return results


def create_dense_retriever(
    settings: Settings,
    embedding_client: BaseEmbedding | None = None,
    vector_store: BaseVectorStore | None = None,
) -> DenseRetriever:
    """创建 DenseRetriever；未传入的依赖从对应 factory 自动创建。"""
    # 延迟导入避开循环依赖
    if embedding_client is None:
        from src.libs.embedding.embedding_factory import EmbeddingFactory
        embedding_client = EmbeddingFactory.create(settings)

    if vector_store is None:
        from src.libs.vector_store.vector_store_factory import VectorStoreFactory
        vector_store = VectorStoreFactory.create(settings)

    return DenseRetriever(
        settings=settings,
        embedding_client=embedding_client,
        vector_store=vector_store,
    )
