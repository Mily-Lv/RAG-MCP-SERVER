"""OpenAI 协议 Vision LLM 实现：接收文本 + 图片，settings 带 azure_endpoint 时自动转 Azure 兼容模式。"""

from __future__ import annotations

import base64
import io
import os
from pathlib import Path
from typing import Any

from src.libs.llm.base_llm import ChatResponse, Message
from src.libs.llm.base_vision_llm import BaseVisionLLM, ImageInput


class OpenAIVisionLLMError(RuntimeError):
    """OpenAI 兼容 Vision 接口调用失败。"""


class OpenAIVisionLLM(BaseVisionLLM):
    """OpenAI 协议 Vision LLM；图片超过 max_image_size 时自动缩图再转 base64。

    配置中存在 azure_endpoint 时切到 Azure 兼容模式（deployment 路径 + api-key 请求头
    + api-version）。配置项优先读 vision_llm 段，缺失项回退到 llm 段。
    """

    DEFAULT_BASE_URL = "https://api.openai.com/v1"
    DEFAULT_MAX_IMAGE_SIZE = 2048  # 像素
    provider_name = "OpenAI Vision"  # 子类覆盖此属性即可自定义错误信息前缀

    def __init__(
        self,
        settings: Any,
        api_key: str | None = None,
        base_url: str | None = None,
        max_image_size: int | None = None,
        **kwargs: Any,
    ) -> None:
        """初始化；配置项优先级均为显式参数 > vision_llm 段 > llm 段 > 环境变量 / 默认值。"""
        vision_settings = getattr(settings, "vision_llm", None)

        # temperature / max_tokens 直接沿用 llm 段
        self.default_temperature = getattr(settings.llm, 'temperature', 0.0)
        self.default_max_tokens = getattr(settings.llm, 'max_tokens', 4096)

        # 模型名 / deployment 名
        vision_model = getattr(vision_settings, 'model', None) if vision_settings else None
        vision_dep = getattr(vision_settings, 'deployment_name', None) if vision_settings else None
        self.model = vision_dep or vision_model or settings.llm.model

        vision_max_size = getattr(vision_settings, 'max_image_size', None) if vision_settings else None
        self.max_image_size = max_image_size or vision_max_size or self.DEFAULT_MAX_IMAGE_SIZE

        # api_key: 显式参数 > vision_llm 段 > llm 段 > 环境变量
        self.api_key = api_key
        if not self.api_key and vision_settings:
            self.api_key = getattr(vision_settings, 'api_key', None)
        if not self.api_key:
            self.api_key = getattr(settings.llm, 'api_key', None)
        if not self.api_key:
            self.api_key = os.environ.get("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError(
                "OpenAI API key not provided. Set in settings.yaml (vision_llm.api_key), "
                "OPENAI_API_KEY environment variable, or pass api_key parameter."
            )

        # 检测 Azure 兼容模式
        azure_endpoint = None
        if vision_settings:
            azure_endpoint = getattr(vision_settings, 'azure_endpoint', None)
        if not azure_endpoint:
            azure_endpoint = getattr(settings.llm, 'azure_endpoint', None)

        self.api_version = None
        if vision_settings:
            self.api_version = getattr(vision_settings, 'api_version', None)
        if not self.api_version:
            self.api_version = getattr(settings.llm, 'api_version', None)

        self._use_azure_auth = False

        if base_url:
            self.base_url = base_url
        elif azure_endpoint:
            # Azure 兼容模式
            self.base_url = (
                f"{azure_endpoint.rstrip('/')}/openai/deployments/{self.model}"
            )
            self._use_azure_auth = True
            if not self.api_version:
                self.api_version = "2024-02-15-preview"
        else:
            # 与文本 LLM 同一个坑：不尊重配置的 base_url 会静默打到 api.openai.com，
            # 导致每次图片描述都报与真实原因无关的 401。
            settings_base_url = None
            if vision_settings:
                settings_base_url = getattr(vision_settings, 'base_url', None)
            if not settings_base_url:
                settings_base_url = getattr(settings.llm, 'base_url', None)
            self.base_url = settings_base_url if settings_base_url else self.DEFAULT_BASE_URL

        self._extra_config = kwargs

    def chat_with_image(
        self,
        text: str,
        image: ImageInput,
        messages: list[Message] | None = None,
        trace: Any | None = None,
        **kwargs: Any,
    ) -> ChatResponse:
        """根据文本提示与图片生成回复；图片先经 preprocess_image 压缩再编为 base64。"""
        self.validate_text(text)
        self.validate_image(image)

        processed_image = self.preprocess_image(
            image,
            max_size=(self.max_image_size, self.max_image_size)
        )

        image_base64 = self._get_image_base64(processed_image)

        temperature = kwargs.get("temperature", self.default_temperature)
        max_tokens = kwargs.get("max_tokens", self.default_max_tokens)

        api_messages = []
        if messages:
            api_messages.extend([{"role": m.role, "content": m.content} for m in messages])

        # 当前轮的文本 + 图片消息
        current_message = {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": text
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{processed_image.mime_type};base64,{image_base64}"
                    }
                }
            ]
        }
        api_messages.append(current_message)

        try:
            response_data = self._call_api(
                messages=api_messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )

            content = response_data["choices"][0]["message"]["content"]
            usage = response_data.get("usage")

            return ChatResponse(
                content=content,
                model=response_data.get("model", self.model),
                usage=usage,
                raw_response=response_data,
            )
        except KeyError as e:
            raise OpenAIVisionLLMError(
                f"[{self.provider_name}/{self.model}] Unexpected response format: missing key {e}"
            ) from e
        except Exception as e:
            if isinstance(e, OpenAIVisionLLMError):
                raise
            raise OpenAIVisionLLMError(
                f"[{self.provider_name}/{self.model}] API call failed: {type(e).__name__}: {e}"
            ) from e

    def preprocess_image(
        self,
        image: ImageInput,
        max_size: tuple[int, int] | None = None,
    ) -> ImageInput:
        """超过 max_size 时按比例缩图以减小请求体积；未装 PIL 或已是 base64 则原样返回。"""
        if not max_size:
            return image

        try:
            from PIL import Image
        except ImportError:
            return image

        if image.data:
            image_bytes = image.data
        elif image.path:
            image_bytes = Path(image.path).read_bytes()
        elif image.base64:
            return image
        else:
            return image

        img = Image.open(io.BytesIO(image_bytes))
        width, height = img.size

        max_width, max_height = max_size
        if width <= max_width and height <= max_height:
            return image

        # 保持宽高比缩放
        ratio = min(max_width / width, max_height / height)
        new_size = (int(width * ratio), int(height * ratio))

        img_resized = img.resize(new_size, Image.Resampling.LANCZOS)

        buffer = io.BytesIO()
        img_format = img.format or "PNG"
        img_resized.save(buffer, format=img_format)
        compressed_bytes = buffer.getvalue()

        return ImageInput(
            data=compressed_bytes,
            mime_type=image.mime_type
        )

    def _get_image_base64(self, image: ImageInput) -> str:
        """将 ImageInput 转为 base64 字符串。"""
        try:
            if image.base64:
                return image.base64
            elif image.data:
                return base64.b64encode(image.data).decode("utf-8")
            elif image.path:
                image_bytes = Path(image.path).read_bytes()
                return base64.b64encode(image_bytes).decode("utf-8")
            else:
                raise ValueError("ImageInput has no valid data source")
        except Exception as e:
            raise OpenAIVisionLLMError(
                f"[{self.provider_name}/{self.model}] Failed to encode image: {e}"
            ) from e

    def _call_api(
        self,
        messages: list[dict],
        temperature: float,
        max_tokens: int,
    ) -> dict:
        """实际发起 HTTP 请求；单独抽出以便测试 mock。"""
        import httpx

        url = f"{self.base_url.rstrip('/')}/chat/completions"
        if self.api_version:
            url += f"?api-version={self.api_version}"

        if self._use_azure_auth:
            headers = {
                "api-key": self.api_key,
                "Content-Type": "application/json",
            }
        else:
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            }

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        try:
            with httpx.Client(timeout=60.0) as client:
                response = client.post(url, json=payload, headers=headers)

                if response.status_code != 200:
                    error_detail = self._parse_error_response(response)
                    raise OpenAIVisionLLMError(
                        f"[{self.provider_name}/{self.model}] API error (HTTP {response.status_code}): {error_detail}"
                    )

                return response.json()
        except httpx.TimeoutException as e:
            raise OpenAIVisionLLMError(
                f"[{self.provider_name}/{self.model}] Request timed out after 60 seconds"
            ) from e
        except httpx.RequestError as e:
            raise OpenAIVisionLLMError(
                f"[{self.provider_name}/{self.model}] Connection failed: {type(e).__name__}: {e}"
            ) from e

    def _parse_error_response(self, response: Any) -> str:
        """从错误响应中提取可读的错误信息。"""
        try:
            error_data = response.json()
            if "error" in error_data:
                error = error_data["error"]
                if isinstance(error, dict):
                    return error.get("message", str(error))
                return str(error)
            return response.text
        except Exception:
            return response.text or "Unknown error"
