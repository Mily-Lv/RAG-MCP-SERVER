"""MCP 工具 list_collections：列出向量库中的所有 collection 及其统计。"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mcp import types

if TYPE_CHECKING:
    from src.core.settings import Settings
    from src.mcp_server.protocol_handler import ProtocolHandler

logger = logging.getLogger(__name__)


TOOL_NAME = "list_collections"
TOOL_DESCRIPTION = """List all available document collections in the knowledge base.

Returns information about each collection including:
- Collection name
- Document count (if include_stats=true)
- Collection metadata

Use this tool to discover available collections before querying.
"""

TOOL_INPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "include_stats": {
            "type": "boolean",
            "description": "Whether to include statistics (document count) for each collection.",
            "default": True,
        },
    },
    "required": [],
}


@dataclass
class CollectionInfo:
    """单个 collection 的名称、数量与元数据。"""
    name: str
    count: int | None = None
    metadata: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """转为字典，空值字段不输出。"""
        result: dict[str, Any] = {"name": self.name}
        if self.count is not None:
            result["count"] = self.count
        if self.metadata:
            result["metadata"] = self.metadata
        return result


@dataclass
class ListCollectionsConfig:
    """list_collections 的配置：ChromaDB 目录与 include_stats 默认值。"""
    persist_directory: str = "./data/db/chroma"
    include_stats_default: bool = True


class ListCollectionsTool:
    """封装 list_collections 的执行逻辑；目录缺失或查询失败时返回空列表。"""

    def __init__(
        self,
        settings: Settings | None = None,
        config: ListCollectionsConfig | None = None,
    ) -> None:
        """初始化；settings 与 config 为 None 时在首次使用时加载/推导。"""
        self._settings = settings
        self._config = config

    @property
    def settings(self) -> Settings:
        """返回配置，尚未加载则先加载。"""
        if self._settings is None:
            from src.core.settings import load_settings
            self._settings = load_settings()
        return self._settings

    @property
    def config(self) -> ListCollectionsConfig:
        """返回工具配置，必要时从 settings 推导。"""
        if self._config is None:
            try:
                persist_dir = getattr(
                    self.settings.vector_store,
                    'persist_directory',
                    './data/db/chroma'
                )
            except AttributeError:
                persist_dir = './data/db/chroma'

            self._config = ListCollectionsConfig(
                persist_directory=persist_dir
            )
        return self._config

    def _get_chroma_client(self) -> Any:
        """取得 ChromaDB PersistentClient。"""
        from src.libs.vector_store.chroma_client import create_persistent_client

        persist_path = Path(self.config.persist_directory).resolve()
        if not persist_path.exists():
            # 目录不存在不影响客户端创建，只是会报告无 collection。
            logger.warning(f"ChromaDB directory does not exist: {persist_path}")

        # 串行化构建：MCP 工具处理器并发运行，竞争构建 PersistentClient
        # 会破坏 ChromaDB 的共享缓存，导致本工具误报"无 collection"，
        # 而同一存储上的另一个工具却能正常作答。
        return create_persistent_client(persist_path)

    def list_collections(
        self,
        include_stats: bool = True
    ) -> list[CollectionInfo]:
        """列出所有 collection；客户端或查询失败时返回空列表。"""
        try:
            client = self._get_chroma_client()
        except (ImportError, RuntimeError) as e:
            logger.error(f"Failed to get ChromaDB client: {e}")
            return []

        collections_info: list[CollectionInfo] = []

        try:
            collections = client.list_collections()

            for collection in collections:
                info = CollectionInfo(
                    name=collection.name,
                    metadata=collection.metadata
                )

                if include_stats:
                    try:
                        info.count = collection.count()
                    except Exception as e:
                        logger.warning(
                            f"Failed to get count for collection '{collection.name}': {e}"
                        )
                        info.count = None

                collections_info.append(info)

        except Exception as e:
            logger.error(f"Failed to list collections: {e}")
            return []

        logger.info(f"Found {len(collections_info)} collections")
        return collections_info

    def format_response(
        self,
        collections: list[CollectionInfo]
    ) -> str:
        """把 collection 列表渲染为适合 MCP 响应的 Markdown 文本。"""
        if not collections:
            return "No collections found in the knowledge base."

        lines = [
            f"## Available Collections ({len(collections)} total)\n"
        ]

        for i, coll in enumerate(collections, 1):
            line = f"{i}. **{coll.name}**"

            if coll.count is not None:
                line += f" - {coll.count} documents"

            if coll.metadata:
                # 过滤掉 ChromaDB 内部字段（_ 与 hnsw: 前缀）
                user_metadata = {
                    k: v for k, v in coll.metadata.items()
                    if not k.startswith('_') and not k.startswith('hnsw:')
                }
                if user_metadata:
                    meta_str = ", ".join(f"{k}={v}" for k, v in user_metadata.items())
                    line += f" ({meta_str})"

            lines.append(line)

        return "\n".join(lines)

    async def execute(
        self,
        include_stats: bool = True,
    ) -> types.CallToolResult:
        """执行工具，返回格式化后的 collection 列表。"""
        logger.info(f"Executing list_collections (include_stats={include_stats})")

        try:
            # 阻塞型 ChromaDB I/O 放到线程里，避免堵住事件循环与 MCP stdio 传输。
            collections = await asyncio.to_thread(
                self.list_collections, include_stats=include_stats,
            )
            response_text = self.format_response(collections)

            return types.CallToolResult(
                content=[
                    types.TextContent(
                        type="text",
                        text=response_text,
                    )
                ],
                isError=False,
            )

        except Exception as e:
            logger.exception("Error executing list_collections")
            return types.CallToolResult(
                content=[
                    types.TextContent(
                        type="text",
                        text=f"Error listing collections: {str(e)}",
                    )
                ],
                isError=True,
            )


def register_tool(protocol_handler: ProtocolHandler) -> None:
    """向 ProtocolHandler 注册本工具，由 protocol_handler._register_default_tools() 调用。"""
    tool = ListCollectionsTool()

    async def handler(
        include_stats: bool = True,
    ) -> types.CallToolResult:
        """MCP 调用入口。"""
        return await tool.execute(include_stats=include_stats)

    protocol_handler.register_tool(
        name=TOOL_NAME,
        description=TOOL_DESCRIPTION,
        input_schema=TOOL_INPUT_SCHEMA,
        handler=handler,
    )

    logger.info(f"Registered MCP tool: {TOOL_NAME}")
