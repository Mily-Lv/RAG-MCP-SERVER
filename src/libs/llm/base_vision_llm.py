"""Vision LLM provider 抽象接口：在文本之外接受图片输入，用于图片描述与图文问答。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.libs.llm.base_llm import ChatResponse, Message


@dataclass
class ImageInput:
    """Vision LLM 的图片输入：path / data / base64 三者必须且只能提供一种。"""
    path: str | Path | None = None
    data: bytes | None = None
    base64: str | None = None
    mime_type: str = "image/png"

    def __post_init__(self) -> None:
        """校验恰好提供了一种输入形式。"""
        provided_inputs = sum([
            self.path is not None,
            self.data is not None,
            self.base64 is not None,
        ])
        if provided_inputs == 0:
            raise ValueError("Must provide one of: path, data, or base64")
        if provided_inputs > 1:
            raise ValueError("Must provide exactly one of: path, data, or base64")


class BaseVisionLLM(ABC):
    """Vision LLM provider 抽象基类，由 LLMFactory.create_vision_llm() 按配置实例化。

    实现者须遵守：chat_with_image() 内先调用 validate_text() 与 validate_image()；
    需要压缩、转格等预处理时覆写 preprocess_image() 而不改接口。
    """

    @abstractmethod
    def chat_with_image(
        self,
        text: str,
        image: ImageInput,
        messages: list[Message] | None = None,
        trace: Any | None = None,
        **kwargs: Any,
    ) -> ChatResponse:
        """基于文本提示与图片生成回复。

        Args:
            text: 关于图片的提示或问题
            image: 图片输入（path / bytes / base64）
            messages: 可选历史对话；传入时文本+图片作为最新一条 user 消息追加
            trace: 可选 TraceContext，用于链路观测
            **kwargs: provider 专属参数，如 temperature、max_tokens

        Returns:
            ChatResponse，含生成文本与 token 统计
        """
        pass

    def validate_text(self, text: str) -> None:
        """校验文本提示为非空字符串，否则抛 ValueError。"""
        if not isinstance(text, str):
            raise ValueError(f"Text must be a string, got {type(text).__name__}")
        if not text or not text.strip():
            raise ValueError("Text prompt cannot be empty")

    def validate_image(self, image: ImageInput) -> None:
        """校验输入为 ImageInput 实例，否则抛 ValueError。"""
        if not isinstance(image, ImageInput):
            raise ValueError(
                f"Image must be an ImageInput instance, got {type(image).__name__}"
            )

    def preprocess_image(
        self,
        image: ImageInput,
        max_size: tuple[int, int] | None = None,
    ) -> ImageInput:
        """图片预处理挂点（缩放 / 转格 / 压缩），默认原样返回。

        子类覆写时必须保证幂等：同一输入多次调用结果一致。
        """
        return image
