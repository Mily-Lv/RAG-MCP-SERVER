"""Embedding provider 抽象接口：新增 provider 时只需实现 BaseEmbedding.embed()。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseEmbedding(ABC):
    """Embedding provider 抽象基类，由 EmbeddingFactory 按配置实例化。

    实现者须遵守：embed() 前调用 validate_texts()；按批处理以减少请求数；输出向量
    数量与顺序必须与输入 texts 一致；覆写 get_dimension() 返回本 provider 的维度。

    dimensions 一旦首次摄取完成就不能再改 —— 已存在的 collection 与向量维度绑定。
    """

    @abstractmethod
    def embed(
        self,
        texts: list[str],
        trace: Any | None = None,
        **kwargs: Any,
    ) -> list[list[float]]:
        """批量生成向量。

        Args:
            texts: 待向量化的文本列表，不可为空
            trace: 可选 TraceContext，用于链路观测
            **kwargs: provider 专属参数，如 batch_size、dimensions

        Returns:
            向量列表，长度与顺序与 texts 一致；单个向量的维度由 provider 决定
        """
        pass

    def validate_texts(self, texts: list[str]) -> None:
        """校验文本列表非空、均为字符串且非空白（多数 provider 会拒绝空字符串）。"""
        if not texts:
            raise ValueError("Texts list cannot be empty")

        for i, text in enumerate(texts):
            if not isinstance(text, str):
                raise ValueError(
                    f"Text at index {i} is not a string (type: {type(text).__name__})"
                )
            if not text.strip():
                raise ValueError(
                    f"Text at index {i} is empty or whitespace-only. "
                    "Embedding providers typically reject empty strings."
                )

    def get_dimension(self) -> int:
        """返回本 provider 输出的向量维度；子类必须覆写。"""
        raise NotImplementedError(
            f"{self.__class__.__name__} must implement get_dimension() method"
        )
