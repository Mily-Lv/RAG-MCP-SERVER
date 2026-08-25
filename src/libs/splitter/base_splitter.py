"""文本切分器抽象基类，供工厂按配置切换不同切分策略。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseSplitter(ABC):
    """切分器统一接口。"""

    @abstractmethod
    def split_text(
        self,
        text: str,
        trace: Any | None = None,
        **kwargs: Any,
    ) -> list[str]:
        """把文本切成 chunk 列表。

        Args:
            text: 待切分文本，须为非空字符串。
            trace: 可选 TraceContext。
            **kwargs: 策略专属参数（chunk_size、overlap 等）。

        Returns:
            chunk 列表，顺序须与原文一致。
        """
        pass

    def validate_text(self, text: str) -> None:
        """校验输入文本为非空字符串。"""
        if not isinstance(text, str):
            raise ValueError(f"Input text must be a string, got {type(text).__name__}")
        if not text.strip():
            raise ValueError("Input text cannot be empty or whitespace-only")

    def validate_chunks(self, chunks: list[str]) -> None:
        """校验输出 chunk 列表非空且每项均为非空字符串。"""
        if not isinstance(chunks, list):
            raise ValueError("Chunks must be a list of strings")
        if not chunks:
            raise ValueError("Chunks list cannot be empty")
        for i, chunk in enumerate(chunks):
            if not isinstance(chunk, str):
                raise ValueError(
                    f"Chunk at index {i} is not a string (type: {type(chunk).__name__})"
                )
            if not chunk.strip():
                raise ValueError(
                    f"Chunk at index {i} is empty or whitespace-only"
                )
