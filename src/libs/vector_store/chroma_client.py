"""串行化的 ChromaDB 客户端构建。

``chromadb.PersistentClient`` 不支持并发构建。其 ``SharedSystemClient`` 按路径缓存一个
System，两个线程竞争填充该缓存会使其处于半初始化状态，所有竞争的调用方都会抛出
``ValueError: Could not connect to tenant default_tenant``。缓存预热后构建既廉价又安全，
该竞态仅在冷启动时出现。

这在生产中同样重要，而非仅影响测试：MCP 工具处理器通过 ``asyncio.to_thread`` 并发运行，
而 ``query_knowledge_hub`` / ``list_collections`` / ``get_document_summary`` 各自构建客户端。
竞态失败不只是抛异常——吞掉该异常的工具会报告“未找到集合”，而同一存储上的另一个
工具却能正常作答，即静默的错误答案。

此处选择串行化构建而非缓存客户端：``ChromaStore`` 等调用方拥有其客户端的生命周期并会
调用 ``close()``，共享实例会导致一方的清理破坏另一方的使用。
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# 进程级保护 PersistentClient 的构建。仅在构造函数调用期间持有，绝不跨查询持有。
_CONSTRUCTION_LOCK = threading.Lock()


def create_persistent_client(
    persist_directory: str | Path,
    *,
    allow_reset: bool = True,
    anonymized_telemetry: bool = False,
) -> Any:
    """创建 ``chromadb.PersistentClient``，并串行化并发调用方。

    若持久化目录不存在则创建，与 ChromaDB 将空目录视为空存储的行为一致。

    Args:
        persist_directory: Chroma 存储的磁盘位置。
        allow_reset: 是否允许调用 ``client.reset()``。
        anonymized_telemetry: 是否允许 ChromaDB 上报遥测。

    Returns:
        可直接使用的 ``PersistentClient``。调用方拥有其生命周期，用完应调用 ``close()``。

    Raises:
        ImportError: 未安装 ``chromadb``。
        RuntimeError: 客户端构建失败。
    """
    try:
        import chromadb
        from chromadb.config import Settings as ChromaSettings
    except ImportError as e:
        raise ImportError(
            "chromadb package is required for the Chroma vector store. "
            "Install it with: pip install chromadb"
        ) from e

    persist_path = Path(persist_directory).resolve()
    persist_path.mkdir(parents=True, exist_ok=True)

    try:
        with _CONSTRUCTION_LOCK:
            return chromadb.PersistentClient(
                path=str(persist_path),
                settings=ChromaSettings(
                    anonymized_telemetry=anonymized_telemetry,
                    allow_reset=allow_reset,
                ),
            )
    except Exception as e:
        raise RuntimeError(
            f"Failed to initialize ChromaDB client at '{persist_path}': {e}"
        ) from e
