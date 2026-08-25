"""MCP 工具 get_document_summary：返回指定文档的标题、摘要、标签与分块统计。"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mcp import types

if TYPE_CHECKING:
    from src.core.settings import Settings
    from src.mcp_server.protocol_handler import ProtocolHandler

logger = logging.getLogger(__name__)


TOOL_NAME = "get_document_summary"
TOOL_DESCRIPTION = """Get summary and metadata for a specific document.

Returns structured information about a document including:
- Title (extracted or inferred from content)
- Summary (first chunk preview or metadata summary)
- Tags (document-level tags/categories)
- Source path
- Chunk count

Use this tool after list_collections to get details about specific documents.
"""

TOOL_INPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "doc_id": {
            "type": "string",
            "description": "The document ID to retrieve summary for. Can be full doc_id (e.g., 'doc_abc123') or the hash portion.",
        },
        "collection": {
            "type": "string",
            "description": "Collection name to search in. If not specified, searches the default collection.",
        },
    },
    "required": ["doc_id"],
}


@dataclass
class DocumentSummary:
    """一份文档的摘要信息。"""
    doc_id: str
    title: str
    summary: str
    tags: list[str] = field(default_factory=list)
    source_path: str | None = None
    chunk_count: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """转为字典。"""
        return {
            "doc_id": self.doc_id,
            "title": self.title,
            "summary": self.summary,
            "tags": self.tags,
            "source_path": self.source_path,
            "chunk_count": self.chunk_count,
            "metadata": self.metadata,
        }


@dataclass
class GetDocumentSummaryConfig:
    """get_document_summary 的配置：ChromaDB 目录、默认 collection 与摘要截断长度。"""
    persist_directory: str = "./data/db/chroma"
    default_collection: str = "knowledge_hub"
    summary_max_length: int = 500


class DocumentNotFoundError(Exception):
    """指定 doc_id 的文档不存在。"""

    def __init__(self, doc_id: str, collection: str | None = None):
        self.doc_id = doc_id
        self.collection = collection
        message = f"Document '{doc_id}' not found"
        if collection:
            message += f" in collection '{collection}'"
        super().__init__(message)


class GetDocumentSummaryTool:
    """封装 get_document_summary 的执行逻辑，从向量库读取文档元数据与内容预览。"""

    def __init__(
        self,
        settings: Settings | None = None,
        config: GetDocumentSummaryConfig | None = None,
    ) -> None:
        """初始化；settings 与 config 为 None 时在首次使用时加载/推导。"""
        self._settings = settings
        self._config = config
        self._chroma_client = None

    @property
    def settings(self) -> Settings:
        """返回配置，尚未加载则先加载。"""
        if self._settings is None:
            from src.core.settings import load_settings
            self._settings = load_settings()
        return self._settings

    @property
    def config(self) -> GetDocumentSummaryConfig:
        """返回工具配置，必要时从 settings 推导。"""
        if self._config is None:
            try:
                persist_dir = getattr(
                    self.settings.vector_store,
                    'persist_directory',
                    './data/db/chroma'
                )
                default_collection = getattr(
                    self.settings.vector_store,
                    'collection_name',
                    'knowledge_hub'
                )
            except AttributeError:
                persist_dir = './data/db/chroma'
                default_collection = 'knowledge_hub'

            self._config = GetDocumentSummaryConfig(
                persist_directory=persist_dir,
                default_collection=default_collection,
            )
        return self._config

    def _get_chroma_client(self) -> Any:
        """取得（并缓存）ChromaDB PersistentClient。"""
        if self._chroma_client is not None:
            return self._chroma_client

        from src.libs.vector_store.chroma_client import create_persistent_client

        persist_path = Path(self.config.persist_directory).resolve()
        if not persist_path.exists():
            logger.warning(f"ChromaDB directory does not exist: {persist_path}")

        # 串行化构建：MCP 工具处理器并发运行，而竞争构建
        # PersistentClient 会破坏 ChromaDB 的共享缓存。
        self._chroma_client = create_persistent_client(persist_path)
        return self._chroma_client

    def _get_collection(self, collection_name: str | None = None) -> Any:
        """取得指定 collection，不存在时抛 ValueError。"""
        client = self._get_chroma_client()
        name = collection_name or self.config.default_collection

        try:
            collection = client.get_collection(name=name)
            return collection
        except Exception as e:
            raise ValueError(
                f"Collection '{name}' does not exist: {e}"
            ) from e

    def _find_document_chunks(
        self,
        doc_id: str,
        collection_name: str | None = None,
    ) -> list[dict[str, Any]]:
        """找出属于某文档的所有 chunk。

        先按 source_ref 元数据精确匹配；旧数据可能没有 source_ref，
        因此回退到按 chunk_id 前缀/包含关系匹配。
        """
        collection = self._get_collection(collection_name)

        # 策略 1：按 source_ref 元数据查（chunk 应指回父文档）
        try:
            results = collection.get(
                where={"source_ref": doc_id},
                include=["metadatas", "documents"]
            )

            if results and results.get('ids'):
                chunks = []
                for i, chunk_id in enumerate(results['ids']):
                    chunks.append({
                        'id': chunk_id,
                        'text': results['documents'][i] if results.get('documents') else '',
                        'metadata': results['metadatas'][i] if results.get('metadatas') else {}
                    })
                if chunks:
                    return chunks
        except Exception as e:
            logger.debug(f"source_ref search failed: {e}")

        # 策略 2：按 chunk_id 前缀查，格式为 {doc_id}_{index:04d}_{hash}
        try:
            all_results = collection.get(include=["metadatas", "documents"])

            if all_results and all_results.get('ids'):
                chunks = []
                for i, chunk_id in enumerate(all_results['ids']):
                    if chunk_id.startswith(doc_id) or doc_id in chunk_id:
                        chunks.append({
                            'id': chunk_id,
                            'text': all_results['documents'][i] if all_results.get('documents') else '',
                            'metadata': all_results['metadatas'][i] if all_results.get('metadatas') else {}
                        })
                if chunks:
                    return chunks
        except Exception as e:
            logger.debug(f"ID prefix search failed: {e}")

        return []

    def get_document_summary(
        self,
        doc_id: str,
        collection: str | None = None,
    ) -> DocumentSummary:
        """汇总指定文档的摘要；找不到时抛 DocumentNotFoundError。"""
        chunks = self._find_document_chunks(doc_id, collection)

        if not chunks:
            raise DocumentNotFoundError(doc_id, collection)

        chunks.sort(key=lambda c: c.get('metadata', {}).get('chunk_index', 0))

        # 文档级信息取自第一个 chunk 的元数据
        first_chunk = chunks[0]
        metadata = first_chunk.get('metadata', {})

        title = self._extract_title(metadata, first_chunk.get('text', ''))
        summary = self._extract_summary(chunks)
        tags = self._extract_tags(metadata)
        source_path = metadata.get('source_path', metadata.get('source', None))
        additional_metadata = self._filter_metadata(metadata)

        return DocumentSummary(
            doc_id=doc_id,
            title=title,
            summary=summary,
            tags=tags,
            source_path=source_path,
            chunk_count=len(chunks),
            metadata=additional_metadata,
        )

    def _extract_title(self, metadata: dict[str, Any], first_text: str) -> str:
        """取文档标题，优先级：元数据 title → 首个 Markdown 标题 → 文件名 → Untitled Document。"""
        if metadata.get('title'):
            return str(metadata['title'])

        if first_text:
            lines = first_text.split('\n')
            for line in lines[:10]:  # 只看前 10 行
                line = line.strip()
                if line.startswith('# '):
                    return line[2:].strip()

        source_path = metadata.get('source_path', metadata.get('source'))
        if source_path:
            filename = Path(source_path).stem
            # snake_case / kebab-case 转 Title Case
            title = filename.replace('_', ' ').replace('-', ' ').title()
            return title

        return "Untitled Document"

    def _extract_summary(self, chunks: list[dict[str, Any]]) -> str:
        """取文档摘要：优先用元数据里的 summary，否则用首个 chunk 的正文预览。"""
        for chunk in chunks:
            metadata = chunk.get('metadata', {})
            if metadata.get('summary'):
                return str(metadata['summary'])

        first_text = chunks[0].get('text', '') if chunks else ''
        if first_text:
            summary = first_text.strip()

            # 预览跳过 Markdown 标题行，否则首句往往只是一个标题
            lines = summary.split('\n')
            content_lines = []
            for line in lines:
                line = line.strip()
                if line and not line.startswith('#'):
                    content_lines.append(line)
                    if len(' '.join(content_lines)) > self.config.summary_max_length:
                        break

            summary = ' '.join(content_lines)

            if len(summary) > self.config.summary_max_length:
                summary = summary[:self.config.summary_max_length - 3] + "..."

            return summary if summary else "No content preview available."

        return "No summary available."

    def _extract_tags(self, metadata: dict[str, Any]) -> list[str]:
        """从元数据提取标签，tags 可为列表或逗号分隔字符串，doc_type 也当作标签。"""
        tags = []

        if 'tags' in metadata:
            tag_value = metadata['tags']
            if isinstance(tag_value, list):
                tags.extend(str(t) for t in tag_value)
            elif isinstance(tag_value, str):
                tags.extend(t.strip() for t in tag_value.split(',') if t.strip())

        if metadata.get('doc_type'):
            doc_type = str(metadata['doc_type']).upper()
            if doc_type not in tags:
                tags.append(doc_type)

        return tags

    def _filter_metadata(self, metadata: dict[str, Any]) -> dict[str, Any]:
        """剔除内部字段与已单独展示的字段，只保留对用户有意义的元数据。"""
        exclude_fields = {
            'source_ref', 'chunk_index', 'start_offset', 'end_offset',
            '_placeholder', 'text', 'title', 'summary', 'tags',
            'source_path', 'source'
        }

        return {
            k: v for k, v in metadata.items()
            if k not in exclude_fields and not k.startswith('_')
        }

    def format_response(self, summary: DocumentSummary) -> str:
        """把摘要渲染为适合 MCP 响应的 Markdown 文本。"""
        lines = [
            f"## Document: {summary.title}",
            "",
            f"**Document ID:** `{summary.doc_id}`",
        ]

        if summary.source_path:
            lines.append(f"**Source:** {summary.source_path}")

        lines.append(f"**Chunks:** {summary.chunk_count}")

        if summary.tags:
            tags_str = ", ".join(f"`{tag}`" for tag in summary.tags)
            lines.append(f"**Tags:** {tags_str}")

        lines.extend([
            "",
            "### Summary",
            "",
            summary.summary,
        ])

        if summary.metadata:
            lines.extend([
                "",
                "### Additional Metadata",
                "",
            ])
            for key, value in summary.metadata.items():
                lines.append(f"- **{key}:** {value}")

        return "\n".join(lines)

    def format_error(self, error: Exception) -> str:
        """把异常渲染为面向用户的错误文本。"""
        if isinstance(error, DocumentNotFoundError):
            return f"## Document Not Found\n\n{str(error)}\n\nPlease verify the document ID and collection name."
        elif isinstance(error, ValueError):
            return f"## Invalid Request\n\n{str(error)}"
        else:
            return f"## Error\n\nAn error occurred: {str(error)}"

    async def execute(
        self,
        doc_id: str,
        collection: str | None = None,
    ) -> types.CallToolResult:
        """执行工具，返回格式化摘要或错误信息。"""
        logger.info(f"Executing get_document_summary (doc_id={doc_id}, collection={collection})")

        try:
            # 阻塞型 ChromaDB I/O 放到线程里，避免堵住事件循环与 MCP stdio 传输。
            summary = await asyncio.to_thread(
                self.get_document_summary, doc_id, collection,
            )
            response_text = self.format_response(summary)

            return types.CallToolResult(
                content=[
                    types.TextContent(
                        type="text",
                        text=response_text,
                    )
                ],
                isError=False,
            )

        except DocumentNotFoundError as e:
            logger.warning(f"Document not found: {e}")
            return types.CallToolResult(
                content=[
                    types.TextContent(
                        type="text",
                        text=self.format_error(e),
                    )
                ],
                isError=True,
            )

        except Exception as e:
            logger.exception("Error executing get_document_summary")
            return types.CallToolResult(
                content=[
                    types.TextContent(
                        type="text",
                        text=self.format_error(e),
                    )
                ],
                isError=True,
            )


def register_tool(protocol_handler: ProtocolHandler) -> None:
    """向 ProtocolHandler 注册本工具，由 protocol_handler._register_default_tools() 调用。"""
    tool = GetDocumentSummaryTool()

    async def handler(
        doc_id: str,
        collection: str | None = None,
    ) -> types.CallToolResult:
        """MCP 调用入口。"""
        return await tool.execute(doc_id=doc_id, collection=collection)

    protocol_handler.register_tool(
        name=TOOL_NAME,
        description=TOOL_DESCRIPTION,
        input_schema=TOOL_INPUT_SCHEMA,
        handler=handler,
    )

    logger.info(f"Registered MCP tool: {TOOL_NAME}")
