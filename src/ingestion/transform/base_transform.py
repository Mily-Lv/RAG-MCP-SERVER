"""Chunk 转换操作的抽象基类。"""

from abc import ABC, abstractmethod

from src.core.trace.trace_context import TraceContext
from src.core.types import Chunk


class BaseTransform(ABC):
    """Chunk 转换操作的抽象基类。

    单个 chunk 失败不影响其余 chunk；不可恢复错误时返回原 chunk 而不抛异常。
    """

    @abstractmethod
    def transform(
        self,
        chunks: list[Chunk],
        trace: TraceContext | None = None
    ) -> list[Chunk]:
        """转换 chunk 列表，返回等长结果。"""
        pass
