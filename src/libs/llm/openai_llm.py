"""OpenAI 以及任意 OpenAI 兼容网关的文本 LLM 实现（通过 base_url 切换）。"""

from __future__ import annotations

import os
from typing import Any

from src.libs.llm.base_llm import BaseLLM, ChatResponse, Message


class OpenAILLMError(RuntimeError):
    """OpenAI 兼容接口调用失败。"""


class OpenAILLM(BaseLLM):
    """OpenAI 协议文本 LLM；配置 base_url 即可接入任意 OpenAI 兼容网关。

    settings 中存在 azure_endpoint 时自动切到 Azure 兼容模式：拼接 deployment 路径、
    改用 api-key 请求头、附加 api-version。子类只需覆写 DEFAULT_BASE_URL 与 provider_name。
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
        self.model = settings.llm.model
        self.default_temperature = settings.llm.temperature
        self.default_max_tokens = settings.llm.max_tokens

        # api_key: 显式参数 > settings > 环境变量
        self.api_key = (
            api_key
            or getattr(settings.llm, 'api_key', None)
            or os.environ.get("OPENAI_API_KEY")
        )
        if not self.api_key:
            raise ValueError(
                "OpenAI API key not provided. Set in settings.yaml (llm.api_key), "
                "OPENAI_API_KEY environment variable, or pass api_key parameter."
            )

        # 检测 Azure 兼容模式
        azure_endpoint = getattr(settings.llm, 'azure_endpoint', None)
        self.api_version = getattr(settings.llm, 'api_version', None)

        if base_url:
            self.base_url = base_url
            self._use_azure_auth = False
        elif azure_endpoint:
            # Azure 兼容模式：按 deployment 拼接 URL
            deployment = getattr(settings.llm, 'deployment_name', None) or self.model
            self.base_url = f"{azure_endpoint.rstrip('/')}/openai/deployments/{deployment}"
            self._use_azure_auth = True
            if not self.api_version:
                self.api_version = "2024-02-15-preview"
        else:
            # 必须尊重 settings.llm.base_url，否则会静默回退到 api.openai.com，
            # 所有请求都报一个与真实原因无关的 401。
            settings_base_url = getattr(settings.llm, 'base_url', None)
            self.base_url = settings_base_url if settings_base_url else self.DEFAULT_BASE_URL
            self._use_azure_auth = False

        self._extra_config = kwargs

    def chat(
        self,
        messages: list[Message],
        trace: Any | None = None,
        **kwargs: Any,
    ) -> ChatResponse:
        """调用 chat/completions 生成回复，kwargs 可覆盖 temperature / max_tokens / model。"""
        self.validate_messages(messages)

        temperature = kwargs.get("temperature", self.default_temperature)
        max_tokens = kwargs.get("max_tokens", self.default_max_tokens)
        model = kwargs.get("model", self.model)

        api_messages = [{"role": m.role, "content": m.content} for m in messages]

        try:
            response_data = self._call_api(
                messages=api_messages,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
            )

            # 解析响应
            content = response_data["choices"][0]["message"]["content"]
            usage = response_data.get("usage")

            return ChatResponse(
                content=content,
                model=response_data.get("model", model),
                usage=usage,
                raw_response=response_data,
            )
        except KeyError as e:
            raise OpenAILLMError(
                f"[{self.provider_name}/{self.model}] Unexpected response format: missing key {e}"
            ) from e
        except Exception as e:
            if isinstance(e, OpenAILLMError):
                raise
            raise OpenAILLMError(
                f"[{self.provider_name}/{self.model}] API call failed: {type(e).__name__}: {e}"
            ) from e

    def _call_api(
        self,
        messages: list[dict[str, str]],
        model: str,
        temperature: float,
        max_tokens: int,
    ) -> dict[str, Any]:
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
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        try:
            with httpx.Client(timeout=60.0) as client:
                response = client.post(url, json=payload, headers=headers)

                if response.status_code != 200:
                    error_detail = self._parse_error_response(response)
                    raise OpenAILLMError(
                        f"[{self.provider_name}/{self.model}] API error (HTTP {response.status_code}): {error_detail}"
                    )

                return response.json()
        except httpx.TimeoutException as e:
            raise OpenAILLMError(
                f"[{self.provider_name}/{self.model}] Request timed out after 60 seconds"
            ) from e
        except httpx.RequestError as e:
            raise OpenAILLMError(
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
