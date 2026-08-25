"""Evaluator 抽象基类，供工厂按配置切换不同评估后端。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseEvaluator(ABC):
    """评估器统一接口。"""

    @abstractmethod
    def evaluate(
        self,
        query: str,
        retrieved_chunks: list[Any],
        generated_answer: str | None = None,
        ground_truth: Any | None = None,
        trace: Any | None = None,
        **kwargs: Any,
    ) -> dict[str, float]:
        """评估检索与生成质量。

        Args:
            query: 用户查询。
            retrieved_chunks: 待评估的检索结果。
            generated_answer: 可选的生成答案。
            ground_truth: 可选的标准答案（id 或文本）。
            trace: 可选 TraceContext。
            **kwargs: provider 专属参数。

        Returns:
            指标名到分值的字典。
        """
        pass

    def validate_query(self, query: str) -> None:
        """校验 query 为非空字符串。"""
        if not isinstance(query, str):
            raise ValueError(f"Query must be a string, got {type(query).__name__}")
        if not query.strip():
            raise ValueError("Query cannot be empty or whitespace-only")

    def validate_retrieved_chunks(self, retrieved_chunks: list[Any]) -> None:
        """校验检索结果为非空列表。"""
        if not isinstance(retrieved_chunks, list):
            raise ValueError("retrieved_chunks must be a list")
        if not retrieved_chunks:
            raise ValueError("retrieved_chunks cannot be empty")


class NoneEvaluator(BaseEvaluator):
    """空实现：evaluation.enabled=false 时返回空指标，报告打印"(no metrics computed)"而不报错。"""

    def __init__(self, settings: Any = None, **kwargs: Any) -> None:
        self.settings = settings
        self.kwargs = kwargs

    def evaluate(
        self,
        query: str,
        retrieved_chunks: list[Any],
        generated_answer: str | None = None,
        ground_truth: Any | None = None,
        trace: Any | None = None,
        **kwargs: Any,
    ) -> dict[str, float]:
        self.validate_query(query)
        self.validate_retrieved_chunks(retrieved_chunks)
        return {}
