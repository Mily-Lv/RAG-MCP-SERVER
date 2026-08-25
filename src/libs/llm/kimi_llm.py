"""Kimi / Moonshot 文本 LLM（OpenAI 兼容）：默认走 Infini AI 无问芯穹网关。

官方文档：https://platform.moonshot.cn/docs
"""

from __future__ import annotations

import os
from typing import Any

from src.libs.llm.openai_llm import OpenAILLM


class KimiLLMError(RuntimeError):
    """Kimi 接口调用失败。"""


class KimiLLM(OpenAILLM):
    """Kimi 文本 LLM；仅覆写端点（https://cloud.infini-ai.com/maas/coding）与 api_key 解析，
    对话逻辑完全复用 OpenAILLM。api_key 可从 MOONSHOT_API_KEY 或 KIMI_API_KEY 读取。
    """

    DEFAULT_BASE_URL = "https://cloud.infini-ai.com/maas/coding"
    provider_name = "kimi"

    def __init__(
        self,
        settings: Any,
        api_key: str | None = None,
        base_url: str | None = None,
        **kwargs: Any,
    ) -> None:
        """初始化；base_url 与 api_key 的优先级均为显式参数 > settings > 环境变量 > 默认值。"""
        resolved_base = (
            base_url
            or getattr(settings.llm, 'base_url', None)
            or self.DEFAULT_BASE_URL
        )

        resolved_key = (
            api_key
            or getattr(settings.llm, 'api_key', None)
            or os.environ.get("MOONSHOT_API_KEY")
            or os.environ.get("KIMI_API_KEY")
        )
        if not resolved_key:
            raise ValueError(
                "Kimi API key not provided. Set in settings.yaml "
                "(llm.api_key) or MOONSHOT_API_KEY/KIMI_API_KEY environment variable."
            )

        # 交给父类 OpenAILLM 完成其余初始化
        super().__init__(settings, api_key=resolved_key, base_url=resolved_base, **kwargs)
