"""Reranker 抽象基类，供工厂按配置切换不同重排后端。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseReranker(ABC):
    """重排器统一接口。

    实现失败时应向上抛出异常，由上层回退到融合顺序，而不是自行降级。
    """

    @abstractmethod
    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        trace: Any | None = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """对候选结果重排。

        Args:
            query: 用户查询。
            candidates: 候选记录，至少包含 id 与实现所需字段（text、score 等）。
            trace: 可选 TraceContext。
            **kwargs: provider 专属参数（top_k、timeout 等）。

        Returns:
            重排后的候选列表；实现只应改变顺序，不应替换候选对象。
        """
        pass

    def validate_query(self, query: str) -> None:
        """校验 query 为非空字符串。"""
        if not isinstance(query, str):
            raise ValueError(f"Query must be a string, got {type(query).__name__}")
        if not query.strip():
            raise ValueError("Query cannot be empty or whitespace-only")

    def validate_candidates(self, candidates: list[dict[str, Any]]) -> None:
        """校验候选列表非空且每项均为 dict。"""
        if not isinstance(candidates, list):
            raise ValueError("Candidates must be a list of dicts")
        if not candidates:
            raise ValueError("Candidates list cannot be empty")
        for i, candidate in enumerate(candidates):
            if not isinstance(candidate, dict):
                raise ValueError(
                    f"Candidate at index {i} is not a dict (type: {type(candidate).__name__})"
                )


class NoneReranker(BaseReranker):
    """空实现：rerank 关闭或 provider 为 'none' 时返回原顺序。"""

    def __init__(self, settings: Any = None, **kwargs: Any) -> None:
        self.settings = settings
        self.kwargs = kwargs

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        trace: Any | None = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """校验输入后返回候选列表的浅拷贝，顺序不变。"""
        self.validate_query(query)
        self.validate_candidates(candidates)
        return list(candidates)
