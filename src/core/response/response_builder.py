"""把检索结果组装成 MCP 响应：带引用标记的 Markdown 正文、结构化引用数据，
以及可选的图片内容。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from mcp import types

from src.core.response.citation_generator import Citation, CitationGenerator
from src.core.types import RetrievalResult

if TYPE_CHECKING:
    # 运行时在属性内部延迟导入，以免将可选的多模态路径引入导入图；
    # 此处声明使下方的字符串注解对类型检查器可解析。
    from src.core.response.multimodal_assembler import MultimodalAssembler


@dataclass
class MCPToolResponse:
    """MCP 工具的结构化响应。content 为 Markdown，引用标记形如 [1] [2]。"""
    content: str
    citations: list[Citation] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    is_empty: bool = False
    image_contents: list[types.ImageContent] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """转为 MCP 协议的 content + structuredContent 两段结构。"""
        return {
            "content": self.content,
            "structuredContent": {
                "citations": [c.to_dict() for c in self.citations],
                "metadata": self.metadata,
                "isEmpty": self.is_empty,
            }
        }

    def to_mcp_content(self) -> list[types.TextContent | types.ImageContent]:
        """转为 MCP CallToolResult 的 content block 列表（文本 + 可选图片）。"""
        blocks: list[types.TextContent | types.ImageContent] = [
            types.TextContent(
                type="text",
                text=self.content,
            )
        ]

        if self.image_contents:
            blocks.extend(self.image_contents)

        # 引用数据另起一个文本 block 用 JSON 给出，供调用方程序化解析。
        if self.citations or self.metadata:
            import json
            structured = {
                "citations": [c.to_dict() for c in self.citations],
                "metadata": self.metadata,
                "has_images": len(self.image_contents) > 0,
                "image_count": len(self.image_contents),
            }
            blocks.append(
                types.TextContent(
                    type="text",
                    text=f"\n---\n**References (JSON):**\n```json\n{json.dumps(structured, ensure_ascii=False, indent=2)}\n```",
                )
            )

        return blocks

    @property
    def has_images(self) -> bool:
        """响应是否包含图片。"""
        return len(self.image_contents) > 0


class ResponseBuilder:
    """从检索结果构建 MCP 响应，结果带图片引用时自动组装为多模态响应。"""

    def __init__(
        self,
        citation_generator: CitationGenerator | None = None,
        multimodal_assembler: MultimodalAssembler | None = None,
        max_results_in_content: int = 5,
        snippet_max_length: int = 300,
        enable_multimodal: bool = True,
    ) -> None:
        """两个协作对象缺省时各自建默认实例。

        参数：
            max_results_in_content: Markdown 正文里展开几条结果（引用列表仍含全部）
            snippet_max_length: 每条结果摘录的最大字符数
            enable_multimodal: 关闭后不再组装图片
        """
        self.citation_generator = citation_generator or CitationGenerator()
        self.max_results_in_content = max_results_in_content
        self.snippet_max_length = snippet_max_length
        self.enable_multimodal = enable_multimodal

        self._multimodal_assembler = multimodal_assembler

    @property
    def multimodal_assembler(self) -> MultimodalAssembler:
        """延迟创建 MultimodalAssembler，避开两个模块的循环导入。"""
        if self._multimodal_assembler is None:
            from src.core.response.multimodal_assembler import MultimodalAssembler
            self._multimodal_assembler = MultimodalAssembler()
        return self._multimodal_assembler

    def build(
        self,
        results: list[RetrievalResult],
        query: str,
        collection: str | None = None,
        include_images: bool = True,
    ) -> MCPToolResponse:
        """组装完整响应；结果为空时返回带排查建议的空响应。

        参数：
            results: 检索结果，已排序
            query: 原始查询
            collection: 集合名，仅用于文案与图片路径定位
            include_images: 与 enable_multimodal 同时为真才组装图片
        """
        if not results:
            return self._build_empty_response(query, collection)

        citations = self.citation_generator.generate(results)
        content = self._build_markdown_content(results, citations, query)
        metadata = self._build_metadata(query, collection, len(results))

        image_contents: list[types.ImageContent] = []
        if self.enable_multimodal and include_images:
            image_blocks = self.multimodal_assembler.assemble(results, collection)
            image_contents = [
                block for block in image_blocks
                if isinstance(block, types.ImageContent)
            ]
            if image_contents:
                metadata["has_images"] = True
                metadata["image_count"] = len(image_contents)

        return MCPToolResponse(
            content=content,
            citations=citations,
            metadata=metadata,
            is_empty=False,
            image_contents=image_contents,
        )

    def _build_empty_response(
        self,
        query: str,
        collection: str | None = None,
    ) -> MCPToolResponse:
        """无结果时的响应，is_empty 置 True。"""
        content = "## 未找到相关结果\n\n"
        content += f"查询: **{query}**\n\n"

        if collection:
            content += f"在集合 `{collection}` 中未找到与查询相关的文档。\n\n"
        else:
            content += "未找到与查询相关的文档。\n\n"

        content += "**建议:**\n"
        content += "- 尝试使用不同的关键词\n"
        content += "- 检查是否已摄取相关文档\n"
        content += "- 扩大搜索范围（如不指定 collection）\n"

        metadata = self._build_metadata(query, collection, 0)

        return MCPToolResponse(
            content=content,
            citations=[],
            metadata=metadata,
            is_empty=True,
        )

    def _build_markdown_content(
        self,
        results: list[RetrievalResult],
        citations: list[Citation],
        query: str,
    ) -> str:
        """拼接带行内引用标记的 Markdown 正文。"""
        lines = []

        lines.append("## 检索结果\n")
        lines.append(f"针对查询 **\"{query}\"** 找到 {len(results)} 条相关结果:\n")

        display_count = min(len(results), self.max_results_in_content)

        for i, (result, citation) in enumerate(zip(results[:display_count], citations[:display_count])):
            marker = self.citation_generator.format_citation_marker(citation.index)

            lines.append(f"### {marker} 结果 {citation.index}")
            lines.append(f"**相关度:** {citation.score:.2%}")
            lines.append(f"**来源:** `{citation.source}`")

            if citation.page is not None:
                lines.append(f"**页码:** {citation.page}")

            # 正文只展开前 display_count 条，引用列表仍逐条列出全部。
            snippet = self._truncate_text(result.text, self.snippet_max_length)
            lines.append(f"\n> {snippet}\n")

        if len(results) > display_count:
            remaining = len(results) - display_count
            lines.append(f"\n*...还有 {remaining} 条结果未显示*\n")

        lines.append("\n---\n")
        lines.append("## 引用来源\n")

        for citation in citations:
            source_info = f"`{citation.source}`"
            if citation.page is not None:
                source_info += f" (p.{citation.page})"
            lines.append(f"- [{citation.index}] {source_info}")

        return "\n".join(lines)

    def _build_metadata(
        self,
        query: str,
        collection: str | None,
        result_count: int,
    ) -> dict[str, Any]:
        """汇总响应元数据；collection 为空时不写入该键。"""
        metadata = {
            "query": query,
            "result_count": result_count,
        }
        if collection:
            metadata["collection"] = collection
        return metadata

    def _truncate_text(self, text: str, max_length: int) -> str:
        """折叠空白并在词边界截断，超长时补省略号。"""
        if not text:
            return ""

        cleaned = " ".join(text.split())

        if len(cleaned) <= max_length:
            return cleaned

        truncated = cleaned[:max_length].rsplit(" ", 1)[0]
        return truncated + "..."
