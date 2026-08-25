"""Azure OpenAI embedding 实现：使用 AzureOpenAI 客户端，需 endpoint + api_version + deployment。"""

from __future__ import annotations

import os
from typing import Any

from src.libs.embedding.base_embedding import BaseEmbedding


class AzureEmbeddingError(RuntimeError):
    """Azure OpenAI embeddings 接口调用失败。"""


class AzureEmbedding(BaseEmbedding):
    """Azure OpenAI embedding；需 azure_endpoint + api_version + deployment_name。

    Azure 用 deployment_name 代替标准 OpenAI 的 model（未配置时回退为
    settings.embedding.model）。dimensions 首次摄取后不可再改 —— collection 与向量维度绑定。
    """

    DEFAULT_API_VERSION = "2024-02-01"

    def __init__(
        self,
        settings: Any,
        api_key: str | None = None,
        azure_endpoint: str | None = None,
        api_version: str | None = None,
        **kwargs: Any,
    ) -> None:
        """初始化；api_key / azure_endpoint / api_version 的优先级均为显式参数 > settings > 环境变量。"""
        # Azure 用 deployment_name 代替 model，未配置时回退到 model
        self.deployment_name = (
            getattr(settings.embedding, 'deployment_name', None) or
            settings.embedding.model
        )

        self.dimensions = getattr(settings.embedding, 'dimensions', None)

        # api_key: 显式参数 > settings > AZURE_OPENAI_API_KEY > OPENAI_API_KEY
        self.api_key = (
            api_key or
            getattr(settings.embedding, 'api_key', None) or
            os.environ.get("AZURE_OPENAI_API_KEY") or
            os.environ.get("OPENAI_API_KEY")
        )
        if not self.api_key:
            raise ValueError(
                "Azure OpenAI API key not provided. Configure 'api_key' in settings.yaml, "
                "set AZURE_OPENAI_API_KEY environment variable, or pass api_key parameter."
            )

        # azure_endpoint: 显式参数 > settings > 环境变量
        self.azure_endpoint = (
            azure_endpoint or
            getattr(settings.embedding, 'azure_endpoint', None) or
            os.environ.get("AZURE_OPENAI_ENDPOINT")
        )
        if not self.azure_endpoint:
            raise ValueError(
                "Azure OpenAI endpoint not provided. Configure 'azure_endpoint' in settings.yaml, "
                "set AZURE_OPENAI_ENDPOINT environment variable, or pass azure_endpoint parameter."
            )

        # api_version: 显式参数 > settings > 默认值
        self.api_version = (
            api_version or
            getattr(settings.embedding, 'api_version', None) or
            self.DEFAULT_API_VERSION
        )

        self._extra_config = kwargs

    def embed(
        self,
        texts: list[str],
        trace: Any | None = None,
        **kwargs: Any,
    ) -> list[list[float]]:
        """批量生成向量；kwargs 可覆盖 dimensions，输出数量与 texts 一致。"""
        self.validate_texts(texts)

        # 懒导入，避免未用到本 provider 时也要求安装 openai 包
        try:
            from openai import AzureOpenAI
        except ImportError as e:
            raise RuntimeError(
                "OpenAI Python package not installed. "
                "Install with: pip install openai"
            ) from e

        # 初始化客户端
        client = AzureOpenAI(
            api_key=self.api_key,
            azure_endpoint=self.azure_endpoint,
            api_version=self.api_version,
        )

        # Azure 仍叫 model 参数，但传入的必须是 deployment 名
        api_params = {
            "input": texts,
            "model": self.deployment_name,
        }

        # dimensions 仅 text-embedding-3-* 支持，text-embedding-ada-002 传了会报错
        dimensions = kwargs.get("dimensions", self.dimensions)
        if dimensions is not None and "text-embedding-3" in self.deployment_name.lower():
            api_params["dimensions"] = dimensions

        try:
            response = client.embeddings.create(**api_params)
        except Exception as e:
            raise AzureEmbeddingError(
                f"Azure OpenAI Embeddings API call failed: {e}"
            ) from e

        # 响应结构与 OpenAI 完全一致
        try:
            embeddings = [item.embedding for item in response.data]
        except (AttributeError, KeyError) as e:
            raise AzureEmbeddingError(
                f"Failed to parse Azure OpenAI Embeddings API response: {e}"
            ) from e

        # 输出与输入数量必须一致，否则后续写入会错位
        if len(embeddings) != len(texts):
            raise AzureEmbeddingError(
                f"Output length mismatch: expected {len(texts)}, got {len(embeddings)}"
            )

        return embeddings

    def get_dimension(self) -> int | None:
        """返回当前 deployment 的向量维度；无法推断时返回 None。

        deployment 名由用户自定，因此先精确匹配再做包含匹配（长模式优先，
        避免 "embedding-3-large" 被 "embedding-3" 误匹）。
        """
        if self.dimensions is not None:
            return self.dimensions

        deployment_dimensions = {
            "text-embedding-3-small": 1536,
            "text-embedding-3-large": 3072,
            "text-embedding-ada-002": 1536,
        }

        if self.deployment_name in deployment_dimensions:
            return deployment_dimensions[self.deployment_name]

        for model_key in sorted(deployment_dimensions.keys(), key=len, reverse=True):
            if model_key in self.deployment_name:
                return deployment_dimensions[model_key]

        return None
