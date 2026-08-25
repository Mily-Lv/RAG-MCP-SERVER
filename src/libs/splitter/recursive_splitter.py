"""基于 LangChain RecursiveCharacterTextSplitter 的递归切分实现。"""

from __future__ import annotations

from typing import Any

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    RecursiveCharacterTextSplitter = None  # type: ignore[misc, assignment]

from src.libs.splitter.base_splitter import BaseSplitter


class RecursiveSplitter(BaseSplitter):
    """按分隔符层级递归切分文本，尽量保留段落与 Markdown 结构。

    未安装 langchain-text-splitters 时构造即抛 ImportError。
    """

    DEFAULT_SEPARATORS = [
        "\n\n",
        "\n",
        "。", "！", "？", "；", "，",
        ". ", "! ", "? ", "; ", ", ",   # 英文带空格
        ".", "!", "?", ";", ",",        # 英文无空格（紧贴）
        " ",
        "",
    ]

    def __init__(
        self,
        settings: Any,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        separators: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        """初始化。

        Args:
            settings: 应用配置，需包含 ingestion 段。
            chunk_size: 覆盖 settings.ingestion.chunk_size。
            chunk_overlap: 覆盖 settings.ingestion.chunk_overlap。
            separators: 覆盖默认分隔符列表。
            **kwargs: 透传给 LangChain splitter。
        """
        if RecursiveCharacterTextSplitter is None:
            raise ImportError(
                "langchain-text-splitters is not installed. "
                "Install it with: pip install langchain-text-splitters"
            )

        self.settings = settings

        try:
            ingestion_config = settings.ingestion
            self.chunk_size = chunk_size if chunk_size is not None else ingestion_config.chunk_size
            self.chunk_overlap = chunk_overlap if chunk_overlap is not None else ingestion_config.chunk_overlap
        except AttributeError as e:
            raise ValueError(
                "Missing ingestion configuration in settings. "
                "Expected settings.ingestion.chunk_size and settings.ingestion.chunk_overlap"
            ) from e

        if not isinstance(self.chunk_size, int) or self.chunk_size <= 0:
            raise ValueError(f"chunk_size must be a positive integer, got: {self.chunk_size}")

        if not isinstance(self.chunk_overlap, int) or self.chunk_overlap < 0:
            raise ValueError(f"chunk_overlap must be a non-negative integer, got: {self.chunk_overlap}")

        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be less than "
                f"chunk_size ({self.chunk_size})"
            )

        self.separators = separators if separators is not None else self.DEFAULT_SEPARATORS

        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=self.separators,
            length_function=len,
            is_separator_regex=False,
            **kwargs,
        )

    def split_text(
        self,
        text: str,
        trace: Any | None = None,
        **kwargs: Any,
    ) -> list[str]:
        """递归切分文本，返回顺序与原文一致的 chunk 列表。"""
        self.validate_text(text)

        try:
            chunks = self._splitter.split_text(text)

            # LangChain 对极短文本可能返回空列表，此时退回整段文本，
            # 否则下游 validate_chunks 会误判为切分失败。
            if not chunks:
                chunks = [text]

            self.validate_chunks(chunks)

            return chunks

        except Exception as e:
            raise RuntimeError(
                f"RecursiveSplitter failed to split text: {e}. "
                f"Text length: {len(text)}, chunk_size: {self.chunk_size}, "
                f"chunk_overlap: {self.chunk_overlap}"
            ) from e
