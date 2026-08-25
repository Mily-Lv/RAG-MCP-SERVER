"""Kimi / Infini AI Vision LLM（OpenAI 兼容）：默认走 https://cloud.infini-ai.com/maas/coding。"""

from __future__ import annotations

import os
from typing import Any

from src.libs.llm.openai_vision_llm import OpenAIVisionLLM


class KimiVisionLLMError(RuntimeError):
    """Kimi Vision 接口调用失败。"""


class KimiVisionLLM(OpenAIVisionLLM):
    """Kimi Vision LLM；仅覆写端点（https://cloud.infini-ai.com/maas/coding）与 api_key 解析。

    Kimi 的视觉能力与文本共用同一组多模态模型，所以 model 与 llm 段可以相同。
    """

    DEFAULT_BASE_URL = "https://cloud.infini-ai.com/maas/coding"
    provider_name = "kimi Vision"

    def __init__(
        self,
        settings: Any,
        api_key: str | None = None,
        base_url: str | None = None,
        max_image_size: int | None = None,
        **kwargs: Any,
    ) -> None:
        """初始化；base_url 与 api_key 优先级为显式参数 > vision_llm 段 > llm 段 > 环境变量。"""
        vision_settings = getattr(settings, "vision_llm", None)

        resolved_base = (
            base_url
            or (getattr(vision_settings, 'base_url', None) if vision_settings else None)
            or getattr(settings.llm, 'base_url', None)
            or self.DEFAULT_BASE_URL
        )

        resolved_key = api_key
        if not resolved_key and vision_settings:
            resolved_key = getattr(vision_settings, 'api_key', None)
        if not resolved_key:
            resolved_key = getattr(settings.llm, 'api_key', None)
        if not resolved_key:
            resolved_key = os.environ.get("MOONSHOT_API_KEY")
        if not resolved_key:
            resolved_key = os.environ.get("KIMI_API_KEY")
        if not resolved_key:
            raise ValueError(
                "Kimi API key not provided. Set in settings.yaml "
                "(vision_llm.api_key or llm.api_key) or MOONSHOT_API_KEY/KIMI_API_KEY "
                "environment variable."
            )

        # 交给父类 OpenAIVisionLLM 完成其余初始化
        super().__init__(
            settings,
            api_key=resolved_key,
            base_url=resolved_base,
            max_image_size=max_image_size,
            **kwargs
        )
