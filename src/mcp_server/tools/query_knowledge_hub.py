"""MCP 工具 query_knowledge_hub：混合检索（dense + sparse + RRF fusion）加可选 rerank，返回带引用的结果。"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from mcp import types

from src.core.response.response_builder import MCPToolResponse, ResponseBuilder
from src.core.settings import Settings, load_settings, resolve_path
from src.core.trace import TraceCollector, TraceContext
from src.core.types import RetrievalResult

if TYPE_CHECKING:
    from src.core.query_engine.hybrid_search import HybridSearch
    from src.core.query_engine.reranker import CoreReranker

logger = logging.getLogger(__name__)


TOOL_NAME = "query_knowledge_hub"
TOOL_DESCRIPTION = """Search the knowledge base for relevant documents.

This tool uses hybrid search (semantic + keyword) to find the most relevant
documents matching your query. Results include source citations for reference.

Parameters:
- query: Your search question or keywords
- top_k: Maximum number of results (default: 5)
- collection: Limit search to a specific document collection
"""

TOOL_INPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "query": {
            "type": "string",
            "description": "The search query or question to find relevant documents for.",
        },
        "top_k": {
            "type": "integer",
            "description": "Maximum number of results to return.",
            "default": 5,
            "minimum": 1,
            "maximum": 20,
        },
        "collection": {
            "type": "string",
            "description": "Optional collection name to limit the search scope.",
        },
    },
    "required": ["query"],
}


@dataclass
class QueryKnowledgeHubConfig:
    """query_knowledge_hub 的参数默认值与上限。"""
    default_top_k: int = 5
    max_top_k: int = 20
    default_collection: str = "default"
    enable_rerank: bool = True


class QueryKnowledgeHubTool:
    """封装 query_knowledge_hub 的执行逻辑，组合 HybridSearch 与 Reranker 并组装响应。

    组件首次使用时才初始化；检索或 rerank 失败时降级而不中断整条链路。
    """

    def __init__(
        self,
        settings: Settings | None = None,
        config: QueryKnowledgeHubConfig | None = None,
        hybrid_search: HybridSearch | None = None,
        reranker: CoreReranker | None = None,
        response_builder: ResponseBuilder | None = None,
    ) -> None:
        """初始化；各组件参数为 None 时在首次查询时自建（测试可注入替代实现）。"""
        self._settings = settings
        self.config = config or QueryKnowledgeHubConfig()
        self._hybrid_search = hybrid_search
        self._reranker = reranker
        self._embedding_client = None
        self._response_builder = response_builder or ResponseBuilder()

        self._initialized = False
        self._current_collection: str | None = None

    @property
    def settings(self) -> Settings:
        """返回配置，尚未加载则先加载。"""
        if self._settings is None:
            self._settings = load_settings()
        return self._settings

    def _ensure_initialized(self, collection: str) -> None:
        """为目标 collection 准备检索组件。

        缓存策略（在速度与新鲜度之间取舍）：
        - 全程缓存（无状态、不会过期）：embedding 客户端、reranker、
          query processor、settings。
        - collection 变更才重建：vector store（ChromaDB PersistentClient 读
          SQLite，能看到其他进程已提交的写入）、dense retriever、hybrid search。
        - 每次查询自动刷新：BM25 稀疏索引——SparseRetriever._ensure_index_loaded()
          总会从磁盘重新加载，所以缓存 SparseRetriever 对象本身是安全的。
        """
        logger.info(f"Initializing query components for collection: {collection}")

        # 就地导入：避开循环导入，并让重依赖延迟到首次查询才加载。
        from src.core.query_engine.dense_retriever import create_dense_retriever
        from src.core.query_engine.hybrid_search import create_hybrid_search
        from src.core.query_engine.query_processor import QueryProcessor
        from src.core.query_engine.reranker import create_core_reranker
        from src.core.query_engine.sparse_retriever import create_sparse_retriever
        from src.ingestion.storage.bm25_indexer import BM25Indexer
        from src.libs.embedding.embedding_factory import EmbeddingFactory
        from src.libs.vector_store.vector_store_factory import VectorStoreFactory

        if self._embedding_client is None:
            self._embedding_client = EmbeddingFactory.create(self.settings)

        if self._reranker is None:
            self._reranker = create_core_reranker(settings=self.settings)

        # 每次都重建 vector store 与 retriever，使其他进程（如 Dashboard）
        # 刚摄取的数据无需重启 MCP Server 就能被看到。
        vector_store = VectorStoreFactory.create(
            self.settings,
            collection_name=collection,
        )

        dense_retriever = create_dense_retriever(
            settings=self.settings,
            embedding_client=self._embedding_client,
            vector_store=vector_store,
        )

        # BM25Indexer 只持有索引目录路径，SparseRetriever 每次搜索都会
        # 调 _ensure_index_loaded() 从磁盘重载，因此能拿到 Dashboard 写入的数据。
        bm25_indexer = BM25Indexer(index_dir=str(resolve_path(f"data/db/bm25/{collection}")))
        sparse_retriever = create_sparse_retriever(
            settings=self.settings,
            bm25_indexer=bm25_indexer,
            vector_store=vector_store,
        )
        sparse_retriever.default_collection = collection

        query_processor = QueryProcessor()
        self._hybrid_search = create_hybrid_search(
            settings=self.settings,
            query_processor=query_processor,
            dense_retriever=dense_retriever,
            sparse_retriever=sparse_retriever,
        )

        self._current_collection = collection
        self._initialized = True
        logger.info(f"Query components initialized for collection: {collection}")

    async def execute(
        self,
        query: str,
        top_k: int | None = None,
        collection: str | None = None,
    ) -> MCPToolResponse:
        """执行一次查询，返回带引用的 MCPToolResponse；失败时返回错误响应而不抛异常。

        Args:
            query: 查询文本。
            top_k: 返回数量，超过 config.max_top_k 会被限幅。
            collection: 目标 collection，默认为 config.default_collection。
        """
        if not query or not query.strip():
            raise ValueError("Query cannot be empty")

        effective_top_k = min(
            top_k or self.config.default_top_k,
            self.config.max_top_k
        )
        effective_collection = collection or self.config.default_collection

        logger.info(
            f"Executing query_knowledge_hub: query='{query[:50]}...', "
            f"top_k={effective_top_k}, collection={effective_collection}"
        )

        trace = TraceContext(trace_type="query")
        trace.metadata["query"] = query[:200]
        trace.metadata["top_k"] = effective_top_k
        trace.metadata["collection"] = effective_collection
        trace.metadata["source"] = "mcp"

        try:
            # 阻塞型 I/O（embedding API、ChromaDB、BM25）放到线程里跑，
            # 避免堵住事件循环与 MCP stdio 传输。
            import time as _time
            _init_t0 = _time.monotonic()
            await asyncio.to_thread(self._ensure_initialized, effective_collection)
            _init_elapsed = (_time.monotonic() - _init_t0) * 1000.0
            trace.record_stage("initialization", {
                "collection": effective_collection,
                "cold_start": _init_elapsed > 500,  # >500ms ≈ 冷启动
            }, elapsed_ms=_init_elapsed)

            results = await asyncio.to_thread(
                self._perform_search, query, effective_top_k, trace,
            )

            if self.config.enable_rerank and results:
                results = await asyncio.to_thread(
                    self._apply_rerank, query, results, effective_top_k, trace,
                )

            response = self._response_builder.build(
                results=results,
                query=query,
                collection=effective_collection,
            )

            # 写入 trace 供 Dashboard 展示最终命中结果
            trace.metadata["final_results"] = [
                {
                    "chunk_id": r.chunk_id,
                    "score": round(r.score, 4),
                    "text": r.text or "",
                    "source": r.metadata.get("source_path", r.metadata.get("source", "")),
                    "title": r.metadata.get("title", ""),
                }
                for r in results
            ]

            logger.info(
                f"query_knowledge_hub completed: {len(results)} results, "
                f"is_empty={response.is_empty}"
            )

            TraceCollector().collect(trace)
            return response

        except Exception as e:
            logger.exception(f"query_knowledge_hub failed: {e}")
            TraceCollector().collect(trace)
            return self._build_error_response(query, effective_collection, str(e))

    def _perform_search(
        self,
        query: str,
        top_k: int,
        trace: Any | None = None,
    ) -> list[RetrievalResult]:
        """执行混合检索；失败时返回空列表而不抛异常。"""
        if self._hybrid_search is None:
            raise RuntimeError("HybridSearch not initialized")

        # 开启 rerank 时多召回一倍候选，给重排留出调整空间。
        initial_top_k = top_k * 2 if self.config.enable_rerank else top_k

        try:
            results = self._hybrid_search.search(
                query=query,
                top_k=initial_top_k,
                filters=None,
                trace=trace,
                return_details=False,
            )
            return results if isinstance(results, list) else results.results
        except Exception as e:
            logger.warning(f"Hybrid search failed: {e}")
            return []

    def _apply_rerank(
        self,
        query: str,
        results: list[RetrievalResult],
        top_k: int,
        trace: Any | None = None,
    ) -> list[RetrievalResult]:
        """对检索结果重排；rerank 关闭或失败时返回原顺序的前 top_k 条。"""
        if self._reranker is None or not self._reranker.is_enabled:
            return results[:top_k]

        try:
            rerank_result = self._reranker.rerank(
                query=query,
                results=results,
                top_k=top_k,
                trace=trace,
            )

            if rerank_result.used_fallback:
                logger.warning(
                    f"Reranker fallback: {rerank_result.fallback_reason}"
                )

            return rerank_result.results
        except Exception as e:
            logger.warning(f"Reranking failed, using original order: {e}")
            return results[:top_k]

    def _build_error_response(
        self,
        query: str,
        collection: str,
        error_message: str,
    ) -> MCPToolResponse:
        """组装面向用户的错误响应。"""
        content = "## 查询失败\n\n"
        content += f"查询: **{query}**\n"
        content += f"集合: `{collection}`\n\n"
        content += f"**错误信息:** {error_message}\n\n"
        content += "请检查:\n"
        content += "- 数据库连接是否正常\n"
        content += "- 集合是否已创建并包含数据\n"
        content += "- 配置文件是否正确\n"

        return MCPToolResponse(
            content=content,
            citations=[],
            metadata={
                "query": query,
                "collection": collection,
                "error": error_message,
            },
            is_empty=True,
        )


# 模块级单例（首次调用时创建）
_tool_instance: QueryKnowledgeHubTool | None = None


def get_tool_instance(settings: Settings | None = None) -> QueryKnowledgeHubTool:
    """取得（或创建）模块级工具实例。"""
    global _tool_instance
    if _tool_instance is None:
        _tool_instance = QueryKnowledgeHubTool(settings=settings)
    return _tool_instance


async def query_knowledge_hub_handler(
    query: str,
    top_k: int = 5,
    collection: str | None = None,
) -> types.CallToolResult:
    """MCP 工具入口：命中结果含图片时响应会同时包含 ImageContent 与 TextContent。"""
    tool = get_tool_instance()

    try:
        response = await tool.execute(
            query=query,
            top_k=top_k,
            collection=collection,
        )

        # to_mcp_content() 统一处理文本 + 图片的多模态输出
        content_blocks = response.to_mcp_content()

        return types.CallToolResult(
            content=content_blocks,
            isError=response.is_empty and "error" in response.metadata,
        )

    except ValueError as e:
        return types.CallToolResult(
            content=[
                types.TextContent(
                    type="text",
                    text=f"参数错误: {e}",
                )
            ],
            isError=True,
        )
    except Exception as e:
        logger.exception(f"query_knowledge_hub handler error: {e}")
        return types.CallToolResult(
            content=[
                types.TextContent(
                    type="text",
                    text="内部错误: 查询处理失败",
                )
            ],
            isError=True,
        )


def register_tool(protocol_handler) -> None:
    """向 ProtocolHandler 注册本工具。"""
    protocol_handler.register_tool(
        name=TOOL_NAME,
        description=TOOL_DESCRIPTION,
        input_schema=TOOL_INPUT_SCHEMA,
        handler=query_knowledge_hub_handler,
    )
    logger.info(f"Registered MCP tool: {TOOL_NAME}")
