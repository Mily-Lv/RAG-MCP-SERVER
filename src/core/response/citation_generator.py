"""从检索结果生成结构化引用信息，供 MCP 工具返回给调用方标注出处。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.core.types import RetrievalResult


@dataclass
class Citation:
    """单条引用。index 为 1-based，对应正文中的 [1] [2]；page 仅分页文档有。"""
    index: int
    chunk_id: str
    source: str
    score: float
    text_snippet: str
    page: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """转为 JSON 可序列化的 dict；page 与 metadata 为空时不输出该键。"""
        result = {
            "index": self.index,
            "chunk_id": self.chunk_id,
            "source": self.source,
            "score": round(self.score, 4),
            "text_snippet": self.text_snippet,
        }
        if self.page is not None:
            result["page"] = self.page
        if self.metadata:
            result["metadata"] = self.metadata
        return result


class CitationGenerator:
    """将 RetrievalResult 列表转为带序号的 Citation 列表。"""

    def __init__(
        self,
        snippet_max_length: int = 200,
        include_metadata_fields: list[str] | None = None,
    ) -> None:
        """include_metadata_fields 缺省时取 title / section / chunk_index / doc_type。"""
        self.snippet_max_length = snippet_max_length
        self.include_metadata_fields = include_metadata_fields or [
            "title", "section", "chunk_index", "doc_type"
        ]

    def generate(self, results: list[RetrievalResult]) -> list[Citation]:
        """按检索顶序生成引用，序号从 1 开始。"""
        citations = []

        for idx, result in enumerate(results, start=1):
            citation = self._create_citation(idx, result)
            citations.append(citation)

        return citations

    def _create_citation(self, index: int, result: RetrievalResult) -> Citation:
        """从单条检索结果提取引用字段。"""
        metadata = result.metadata or {}

        source = metadata.get("source_path", "unknown")

        # page 在不同 loader 里可能是 int 也可能是字符串，转不了就当作无页码。
        page = metadata.get("page") or metadata.get("page_num")
        if page is not None:
            try:
                page = int(page)
            except (ValueError, TypeError):
                page = None

        text_snippet = self._generate_snippet(result.text)

        extra_metadata = {}
        for field_name in self.include_metadata_fields:
            if field_name in metadata and field_name not in ("source_path", "page", "page_num"):
                extra_metadata[field_name] = metadata[field_name]

        return Citation(
            index=index,
            chunk_id=result.chunk_id,
            source=source,
            score=result.score,
            text_snippet=text_snippet,
            page=page,
            metadata=extra_metadata,
        )

    def _generate_snippet(self, text: str) -> str:
        """折叠空白并截断到 snippet_max_length，截断时在词边界断开并补省略号。"""
        if not text:
            return ""

        cleaned = " ".join(text.split())

        if len(cleaned) <= self.snippet_max_length:
            return cleaned

        truncated = cleaned[:self.snippet_max_length].rsplit(" ", 1)[0]
        return truncated + "..."

    def format_citation_marker(self, index: int) -> str:
        """生成行内引用标记，形如 "[1]"。"""
        return f"[{index}]"
