"""LLM provider 抽象接口：新增 provider 时只需实现 BaseLLM.chat()。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass
class Message:
    """一条对话消息，role 限定为 system / user / assistant。"""
    role: str
    content: str


@dataclass
class ChatResponse:
    """LLM 对话结果；usage 为 token 统计，raw_response 保留原始响应便于排查。"""
    content: str
    model: str
    usage: dict[str, int] | None = None
    raw_response: Any | None = None


class BaseLLM(ABC):
    """LLM provider 抽象基类，由 LLMFactory 按配置实例化。

    实现者须遵守：chat() 内先调用 validate_messages()；失败时抛自身的 provider
    异常并链接原始异常，错误信息带 provider/model 前缀便于定位。
    """

    @abstractmethod
    def chat(
        self,
        messages: list[Message],
        trace: Any | None = None,
        **kwargs: Any,
    ) -> ChatResponse:
        """生成对话回复。

        Args:
            messages: 对话消息列表，不可为空
            trace: 可选 TraceContext，用于链路观测
            **kwargs: provider 专属参数，如 temperature、max_tokens

        Returns:
            ChatResponse，含生成文本与 token 统计
        """
        pass

    def validate_messages(self, messages: list[Message]) -> None:
        """校验消息列表非空、role 合法、content 非空白，否则抛 ValueError。"""
        if not messages:
            raise ValueError("Messages list cannot be empty")

        valid_roles = {"system", "user", "assistant"}
        for i, msg in enumerate(messages):
            if not isinstance(msg, Message):
                raise ValueError(f"Message at index {i} is not a Message instance")
            if msg.role not in valid_roles:
                raise ValueError(
                    f"Message at index {i} has invalid role '{msg.role}'. "
                    f"Must be one of: {valid_roles}"
                )
            if not msg.content or not msg.content.strip():
                raise ValueError(f"Message at index {i} has empty content")
