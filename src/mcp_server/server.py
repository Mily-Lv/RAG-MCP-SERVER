"""MCP 服务器入口：官方 SDK + stdio 传输，stdout 只走协议消息、日志全部进 stderr。"""

from __future__ import annotations

import asyncio
import sys
from typing import TYPE_CHECKING

from src.mcp_server.protocol_handler import create_mcp_server
from src.observability.logger import get_logger

if TYPE_CHECKING:
    pass


SERVER_NAME = "RAG-MCP-SERVER"
SERVER_VERSION = "0.1.0"


def _redirect_all_loggers_to_stderr() -> None:
    """把根 logger 的所有流处理器改到 stderr。

    MCP stdio 传输把 stdout 留给 JSON-RPC，任何写往 stdout 的日志都会破坏协议流。
    """
    import logging as _logging

    root = _logging.getLogger()
    stderr_handler = _logging.StreamHandler(sys.stderr)
    stderr_handler.setFormatter(
        _logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    )
    # 移除可能指向 stdout 的既有 StreamHandler（FileHandler 保留）
    for handler in root.handlers[:]:
        if isinstance(handler, _logging.StreamHandler) and not isinstance(
            handler, _logging.FileHandler
        ):
            root.removeHandler(handler)
    root.addHandler(stderr_handler)


def _preload_heavy_imports() -> None:
    """在主线程预先导入重依赖，避免工作线程里的 import 死锁。

    MCP SDK 用 anyio + 后台线程做 stdin/stdout I/O。工具处理器里的
    asyncio.to_thread(fn) 会在新线程执行 fn，若 fn 首次 import chromadb
    （连带 onnxruntime、numpy、sqlite3 C 扩展），该导入会与 stdin 读取线程
    争抢 Python 全局导入锁而死锁。在 anyio 启动 I/O 线程之前先导入，
    之后工作线程的 import 直接命中 sys.modules 立即返回。
    """
    try:
        import chromadb  # noqa: F401
        import chromadb.config  # noqa: F401
    except ImportError:
        pass  # 安装时为可选依赖

    # 工具处理器会在 asyncio.to_thread 内部延迟导入的内部模块
    try:
        import src.core.query_engine.dense_retriever  # noqa: F401
        import src.core.query_engine.hybrid_search  # noqa: F401
        import src.core.query_engine.query_processor  # noqa: F401
        import src.core.query_engine.reranker  # noqa: F401
        import src.core.query_engine.sparse_retriever  # noqa: F401
        import src.ingestion.storage.bm25_indexer  # noqa: F401
        import src.libs.embedding.embedding_factory  # noqa: F401
        import src.libs.vector_store.vector_store_factory  # noqa: F401
    except ImportError:
        pass


async def run_stdio_server_async() -> int:
    """以 stdio 传输异步运行 MCP 服务器，返回退出码。"""
    # 就地导入，未安装 mcp 时不影响模块加载
    import mcp.server.stdio

    _redirect_all_loggers_to_stderr()
    _preload_heavy_imports()

    logger = get_logger(log_level="INFO")
    logger.info("Starting MCP server (stdio transport) with official SDK.")

    server = create_mcp_server(SERVER_NAME, SERVER_VERSION)

    async with mcp.server.stdio.stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            server.create_initialization_options(),
        )

    logger.info("MCP server shutting down.")
    return 0


def run_stdio_server() -> int:
    """run_stdio_server_async 的同步包装，返回退出码。"""
    return asyncio.run(run_stdio_server_async())


def main() -> int:
    """stdio MCP 服务器入口。"""
    return run_stdio_server()


if __name__ == "__main__":
    sys.exit(main())
