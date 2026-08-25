"""SiliconFlow（硅基流动）embedding（OpenAI 兼容）：主提供中文 BGE 系列模型。

官方文档：https://siliconflow.cn/docs
"""

from __future__ import annotations

import os
from typing import Any

from src.libs.embedding.openai_embedding import OpenAIEmbedding


class SiliconFlowEmbeddingError(RuntimeError):
    """SiliconFlow embeddings 接口调用失败。"""


class SiliconFlowEmbedding(OpenAIEmbedding):
    """SiliconFlow embedding；仅覆写端点（https://api.siliconflow.cn/v1）与 api_key 解析。

    dimensions 必须与模型匹配：bge-m3 / bge-large-zh-v1.5 = 1024，bge-base-zh-v1.5 = 768，
    bge-small-zh-v1.5 = 512；首次摄取后不可再改 —— collection 与向量维度绑定。
    """

    DEFAULT_BASE_URL = "https://api.siliconflow.cn/v1"
    provider_name = "siliconflow"

    def __init__(
        self,
        settings: Any,
        api_key: str | None = None,
        base_url: str | None = None,
        **kwargs: Any,
    ) -> None:
        """初始化；base_url 与 api_key 的优先级为显式参数 > settings > 环境变量 > 默认值。"""
        resolved_base = (
            base_url
            or getattr(settings.embedding, 'base_url', None)
            or self.DEFAULT_BASE_URL
        )

        resolved_key = (
            api_key
            or getattr(settings.embedding, 'api_key', None)
            or os.environ.get("SILICONFLOW_API_KEY")
        )
        if not resolved_key:
            raise ValueError(
                "SiliconFlow API key not provided. Set in settings.yaml "
                "(embedding.api_key) or SILICONFLOW_API_KEY environment variable."
            )

        # 交给父类 OpenAIEmbedding 完成其余初始化
        super().__init__(settings, api_key=resolved_key, base_url=resolved_base, **kwargs)
