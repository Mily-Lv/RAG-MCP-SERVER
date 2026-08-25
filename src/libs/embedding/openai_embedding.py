"""OpenAI 以及任意 OpenAI 兼容网关的 embedding 实现（通过 base_url 切换）。"""

from __future__ import annotations

import os
from typing import Any

from src.libs.embedding.base_embedding import BaseEmbedding


class OpenAIEmbeddingError(RuntimeError):
    """OpenAI 兼容 embeddings 接口调用失败。"""


class OpenAIEmbedding(BaseEmbedding):
    """OpenAI 协议 embedding；配置 base_url 即可接入任意 OpenAI 兼容网关。

    settings 中存在 azure_endpoint 时自动切到 Azure 兼容模式。dimensions 只对
    text-embedding-3-* 生效，且首次摄取后不可再改 —— collection 与向量维度绑定。
    子类只需覆写 DEFAULT_BASE_URL 与 provider_name。
    """

    DEFAULT_BASE_URL = "https://api.openai.com/v1"
    provider_name = "OpenAI"  # 子类覆盖此属性即可自定义错误信息前缀

    def __init__(
        self,
        settings: Any,
        api_key: str | None = None,
        base_url: str | None = None,
        **kwargs: Any,
    ) -> None:
        """初始化；api_key 与 base_url 的优先级为显式参数 > settings > 环境变量 > 默认值。"""
        self.model = settings.embedding.model

        self.dimensions = getattr(settings.embedding, 'dimensions', None)

        # api_key: 显式参数 > settings > 环境变量
        self.api_key = (
            api_key
            or getattr(settings.embedding, 'api_key', None)
            or os.environ.get("OPENAI_API_KEY")
        )
        if not self.api_key:
            raise ValueError(
                "OpenAI API key not provided. Set in settings.yaml (embedding.api_key), "
                "OPENAI_API_KEY environment variable, or pass api_key parameter."
            )

        # 检测 Azure 兼容模式
        azure_endpoint = getattr(settings.embedding, 'azure_endpoint', None)
        self.api_version = getattr(settings.embedding, 'api_version', None)
        self._use_azure_auth = False

        if base_url:
            self.base_url = base_url
        elif azure_endpoint:
            # Azure 兼容模式：按 deployment 拼接 URL
            deployment = getattr(settings.embedding, 'deployment_name', None) or self.model
            self.base_url = f"{azure_endpoint.rstrip('/')}/openai/deployments/{deployment}"
            self._use_azure_auth = True
            if not self.api_version:
                self.api_version = "2024-02-15-preview"
        else:
            settings_base_url = getattr(settings.embedding, 'base_url', None)
            self.base_url = settings_base_url if settings_base_url else self.DEFAULT_BASE_URL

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
            from openai import OpenAI
        except ImportError as e:
            raise RuntimeError(
                "OpenAI Python package not installed. "
                "Install with: pip install openai"
            ) from e

        # 初始化客户端
        client_kwargs = {
            "api_key": self.api_key,
            "base_url": self.base_url,
            # 设置 15 秒超时，防止网络挂起时请求无限等待
            "timeout": self._extra_config.get("timeout", 15.0),
        }
        # Azure 兼容模式：追加 api-version 查询参数与 api-key 请求头
        if self._use_azure_auth and self.api_version:
            client_kwargs["default_query"] = {"api-version": self.api_version}
            client_kwargs["default_headers"] = {"api-key": self.api_key}

        client = OpenAI(**client_kwargs)

        api_params = {
            "input": texts,
            "model": self.model,
        }

        # dimensions 仅 text-embedding-3-* 支持，text-embedding-ada-002 传了会报错
        dimensions = kwargs.get("dimensions", self.dimensions)
        if dimensions is not None and self.model.startswith("text-embedding-3"):
            api_params["dimensions"] = dimensions

        # 显式指定 encoding_format="float"：OpenAI SDK 默认用 base64，而很多兼容网关
        # （如 SiliconFlow、Moonshot）不支持 base64，会直接返回 400。
        api_params["encoding_format"] = "float"

        try:
            response = client.embeddings.create(**api_params)
        except Exception as e:
            raise OpenAIEmbeddingError(
                f"[{self.provider_name}/{self.model}] Embeddings API call failed: {e}"
            ) from e

        # response.data 为带 .embedding 属性的对象列表
        try:
            embeddings = [item.embedding for item in response.data]
        except (AttributeError, KeyError) as e:
            raise OpenAIEmbeddingError(
                f"[{self.provider_name}/{self.model}] Failed to parse Embeddings API response: {e}"
            ) from e

        # 输出与输入数量必须一致，否则后续写入会错位
        if len(embeddings) != len(texts):
            raise OpenAIEmbeddingError(
                f"[{self.provider_name}/{self.model}] Output length mismatch: expected {len(texts)}, got {len(embeddings)}"
            )

        return embeddings

    def get_dimension(self) -> int | None:
        """返回当前模型的向量维度；未配置且模型不在已知表中时返回 None。"""
        if self.dimensions is not None:
            return self.dimensions

        model_dimensions = {
            "text-embedding-3-small": 1536,
            "text-embedding-3-large": 3072,
            "text-embedding-ada-002": 1536,
        }

        return model_dimensions.get(self.model)
