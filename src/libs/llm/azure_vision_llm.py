"""Azure OpenAI Vision LLM 实现：使用 deployment 路径 + api-key 请求头调用多模态模型。"""

from __future__ import annotations

import base64
import io
import os
from pathlib import Path
from typing import Any

import requests

from src.libs.llm.base_llm import ChatResponse, Message
from src.libs.llm.base_vision_llm import BaseVisionLLM, ImageInput


class AzureVisionLLMError(RuntimeError):
    """Azure Vision 接口调用失败。"""


class AzureVisionLLM(BaseVisionLLM):
    """Azure OpenAI Vision LLM；需 endpoint + deployment_name + api_version，认证走 api-key 请求头。

    配置项优先读 vision_llm 段，缺失项回退到 llm 段或环境变量；图片超过
    max_image_size 时自动缩图以满足 Azure 的体积限制。
    """

    DEFAULT_API_VERSION = "2024-02-15-preview"
    DEFAULT_MAX_IMAGE_SIZE = 2048  # 像素

    def __init__(
        self,
        settings: Any,
        api_key: str | None = None,
        endpoint: str | None = None,
        deployment_name: str | None = None,
        api_version: str | None = None,
        max_image_size: int | None = None,
        **kwargs: Any,
    ) -> None:
        """初始化；api_key / endpoint / api_version 的优先级均为显式参数 > vision_llm 段 > 环境变量 > llm 段。"""
        self.deployment_name = deployment_name or settings.llm.model
        self.default_temperature = settings.llm.temperature
        self.default_max_tokens = settings.llm.max_tokens

        vision_settings = getattr(settings, "vision_llm", None)

        # deployment_name: 显式参数 > vision_llm.deployment_name > vision_llm.model > llm.model
        vision_dep = getattr(vision_settings, "deployment_name", None)
        vision_model = getattr(vision_settings, "model", None)
        self.deployment_name = deployment_name or vision_dep or vision_model or settings.llm.model

        vision_max_size = getattr(vision_settings, "max_image_size", None)
        self.max_image_size = max_image_size or vision_max_size or self.DEFAULT_MAX_IMAGE_SIZE

        # api_key: 显式参数 > vision_llm.api_key > AZURE_OPENAI_API_KEY
        self.api_key = api_key
        if not self.api_key and vision_settings and vision_settings.api_key:
             self.api_key = vision_settings.api_key
        if not self.api_key:
             self.api_key = os.environ.get("AZURE_OPENAI_API_KEY")

        if not self.api_key:
            raise ValueError(
                "Azure OpenAI API key not provided. Set AZURE_OPENAI_API_KEY "
                "environment variable or pass api_key parameter."
            )

        # endpoint: 显式参数 > vision_llm.azure_endpoint > 环境变量 > llm.azure_endpoint
        self.endpoint = endpoint
        if not self.endpoint and vision_settings and vision_settings.azure_endpoint:
             self.endpoint = vision_settings.azure_endpoint
        if not self.endpoint:
             self.endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT") or getattr(settings.llm, "azure_endpoint", None)

        if not self.endpoint:
            raise ValueError("Azure OpenAI endpoint not provided.")

        # api_version: 显式参数 > vision_llm.api_version > llm.api_version > 默认值
        self.api_version = api_version
        if not self.api_version and vision_settings and vision_settings.api_version:
             self.api_version = vision_settings.api_version
        if not self.api_version:
             self.api_version = getattr(settings.llm, "api_version", None) or self.DEFAULT_API_VERSION

        # 不在此处创建客户端：每次调用现场发 HTTP 请求，这里只确保凭证齐备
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
        deployment = kwargs.get("deployment_name", self.deployment_name)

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
                deployment=deployment,
                temperature=temperature,
                max_tokens=max_tokens,
            )

            # 解析响应
            content = response_data["choices"][0]["message"]["content"]
            usage = response_data.get("usage")

            return ChatResponse(
                content=content,
                model=response_data.get("model", deployment),
                usage=usage,
                raw_response=response_data,
            )
        except KeyError as e:
            raise AzureVisionLLMError(
                f"[Azure Vision] Unexpected response format: missing key {e}"
            ) from e
        except Exception as e:
            if isinstance(e, AzureVisionLLMError):
                raise
            raise AzureVisionLLMError(
                f"[Azure Vision] API call failed: {type(e).__name__}: {e}"
            ) from e

    def preprocess_image(
        self,
        image: ImageInput,
        max_size: tuple[int, int] | None = None,
    ) -> ImageInput:
        """超过 max_size 时按比例缩图以满足 Azure 体积限制；本方法幂等，尺寸达标时原样返回。"""
        if not max_size:
            return image

        try:
            from PIL import Image
        except ImportError:
            # 未装 PIL 时跳过预处理，而不是直接失败
            return image

        if image.data:
            image_bytes = image.data
        elif image.path:
            image_bytes = Path(image.path).read_bytes()
        elif image.base64:
            # 已编码的图片无法直接缩放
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
        # 尽量保留原格式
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
            raise AzureVisionLLMError(
                f"[Azure Vision] Failed to encode image: {e}"
            ) from e

    def _call_api(
        self,
        messages: list[dict],
        deployment: str,
        temperature: float,
        max_tokens: int,
    ) -> dict:
        """实际发起 HTTP 请求；单独抽出以便测试 mock。"""
        endpoint = self.endpoint.rstrip("/")

        # Azure URL 格式：{endpoint}/openai/deployments/{deployment}/chat/completions?api-version=...
        url = (
            f"{endpoint}/openai/deployments/{deployment}/chat/completions"
            f"?api-version={self.api_version}"
        )

        payload = {
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        headers = {
            "api-key": self.api_key,
            "Content-Type": "application/json"
        }

        try:
            response = requests.post(url, json=payload, headers=headers, timeout=60)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.HTTPError as e:
             error_details = e.response.text if e.response else str(e)
             raise AzureVisionLLMError(
                 f"[Azure Vision] HTTP Error: {e} - Response: {error_details}"
             ) from e
        except requests.exceptions.RequestException as e:
             raise AzureVisionLLMError(
                 f"[Azure Vision] Request failed: {e}"
             ) from e
