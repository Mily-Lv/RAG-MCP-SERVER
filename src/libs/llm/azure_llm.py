"""Azure OpenAI 文本 LLM 实现：用 api-key 请求头与 deployment 路径，与标准 OpenAI 不同。"""

from __future__ import annotations

import os
from typing import Any

from src.libs.llm.base_llm import BaseLLM, ChatResponse, Message


class AzureLLMError(RuntimeError):
    """Azure OpenAI 接口调用失败。"""


class AzureLLM(BaseLLM):
    """Azure OpenAI 文本 LLM；需 endpoint + deployment_name + api_version，认证走 api-key 请求头。

    deployment_name 未配置时回退为 settings.llm.model，Azure 的 URL 按 deployment 而非
    model 组装。
    """

    DEFAULT_API_VERSION = "2024-02-15-preview"

    def __init__(
        self,
        settings: Any,
        api_key: str | None = None,
        endpoint: str | None = None,
        deployment_name: str | None = None,
        api_version: str | None = None,
        **kwargs: Any,
    ) -> None:
        """初始化；api_key / endpoint / api_version 的优先级均为显式参数 > settings > 环境变量。"""
        # deployment_name: 显式参数 > settings.deployment_name > settings.model
        self.deployment_name = (
            deployment_name
            or getattr(settings.llm, 'deployment_name', None)
            or settings.llm.model
        )
        self.default_temperature = settings.llm.temperature
        self.default_max_tokens = settings.llm.max_tokens

        # api_key: 显式参数 > settings > 环境变量
        self.api_key = (
            api_key
            or getattr(settings.llm, 'api_key', None)
            or os.environ.get("AZURE_OPENAI_API_KEY")
        )
        if not self.api_key:
            raise ValueError(
                "Azure OpenAI API key not provided. Set in settings.yaml (llm.api_key), "
                "AZURE_OPENAI_API_KEY environment variable, or pass api_key parameter."
            )

        # endpoint: 显式参数 > settings > 环境变量
        self.endpoint = (
            endpoint
            or getattr(settings.llm, 'azure_endpoint', None)
            or os.environ.get("AZURE_OPENAI_ENDPOINT")
        )
        if not self.endpoint:
            raise ValueError(
                "Azure OpenAI endpoint not provided. Set in settings.yaml (llm.azure_endpoint), "
                "AZURE_OPENAI_ENDPOINT environment variable, or pass endpoint parameter."
            )

        # api_version: 显式参数 > settings > 默认值
        self.api_version = (
            api_version
            or getattr(settings.llm, 'api_version', None)
            or self.DEFAULT_API_VERSION
        )

        self._extra_config = kwargs

    def chat(
        self,
        messages: list[Message],
        trace: Any | None = None,
        **kwargs: Any,
    ) -> ChatResponse:
        """调用 Azure chat/completions 生成回复，kwargs 可覆盖 temperature / max_tokens / deployment_name。"""
        self.validate_messages(messages)

        temperature = kwargs.get("temperature", self.default_temperature)
        max_tokens = kwargs.get("max_tokens", self.default_max_tokens)
        deployment = kwargs.get("deployment_name", self.deployment_name)

        api_messages = [{"role": m.role, "content": m.content} for m in messages]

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
            raise AzureLLMError(
                f"[Azure] Unexpected response format: missing key {e}"
            ) from e
        except Exception as e:
            if isinstance(e, AzureLLMError):
                raise
            raise AzureLLMError(
                f"[Azure] API call failed: {type(e).__name__}: {e}"
            ) from e

    def _call_api(
        self,
        messages: list[dict[str, str]],
        deployment: str,
        temperature: float,
        max_tokens: int,
    ) -> dict[str, Any]:
        """实际发起 HTTP 请求；单独抽出以便测试 mock。"""
        import httpx

        # Azure URL 格式：{endpoint}/openai/deployments/{deployment}/chat/completions?api-version=...
        url = (
            f"{self.endpoint.rstrip('/')}/openai/deployments/{deployment}/"
            f"chat/completions?api-version={self.api_version}"
        )
        headers = {
            "api-key": self.api_key,
            "Content-Type": "application/json",
        }
        payload = {
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        try:
            with httpx.Client(timeout=60.0) as client:
                response = client.post(url, json=payload, headers=headers)

                if response.status_code != 200:
                    error_detail = self._parse_error_response(response)
                    raise AzureLLMError(
                        f"[Azure] API error (HTTP {response.status_code}): {error_detail}"
                    )

                return response.json()
        except httpx.TimeoutException as e:
            raise AzureLLMError(
                "[Azure] Request timed out after 60 seconds"
            ) from e
        except httpx.RequestError as e:
            raise AzureLLMError(
                f"[Azure] Connection failed: {type(e).__name__}: {e}"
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
