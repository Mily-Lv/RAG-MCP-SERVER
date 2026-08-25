"""Ollama 本地推理的文本 LLM 实现：无需 api_key，默认访问 http://localhost:11434。"""

from __future__ import annotations

import os
from typing import Any

from src.libs.llm.base_llm import BaseLLM, ChatResponse, Message


class OllamaLLMError(RuntimeError):
    """Ollama 接口调用失败；错误信息不暴露内部 URL 与凭证。"""


class OllamaLLM(BaseLLM):
    """Ollama 本地 LLM；无需 api_key，base_url 默认 http://localhost:11434。

    与 OpenAI 协议的两个差异：max_tokens 对应 options.num_predict；响应体用
    message.content 而非 choices[]。本地推理较慢，默认超时 120s。
    """

    DEFAULT_BASE_URL = "http://localhost:11434"
    DEFAULT_TIMEOUT = 120.0  # 本地推理较慢，超时需比云端更宽松

    def __init__(
        self,
        settings: Any,
        base_url: str | None = None,
        timeout: float | None = None,
        **kwargs: Any,
    ) -> None:
        """初始化；base_url 优先级为显式参数 > OLLAMA_BASE_URL 环境变量 > 默认值。"""
        self.model = settings.llm.model
        self.default_temperature = settings.llm.temperature
        self.default_max_tokens = settings.llm.max_tokens

        self.base_url = (
            base_url
            or os.environ.get("OLLAMA_BASE_URL")
            or self.DEFAULT_BASE_URL
        )

        self.timeout = timeout or self.DEFAULT_TIMEOUT

        self._extra_config = kwargs

    def chat(
        self,
        messages: list[Message],
        trace: Any | None = None,
        **kwargs: Any,
    ) -> ChatResponse:
        """调用 Ollama /api/chat 生成回复，kwargs 可覆盖 temperature / max_tokens / model。"""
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

            # Ollama 的响应格式与 OpenAI 不同：/api/chat 返回 message，
            # 旧的 generate 接口返回 response，两者都需兼容。
            if "message" in response_data:
                content = response_data["message"]["content"]
            elif "response" in response_data:
                content = response_data["response"]
            else:
                raise OllamaLLMError(
                    "[Ollama] Unexpected response format: missing 'message' or 'response' key"
                )

            # 仅当 Ollama 回传 token 计数时才组装 usage
            usage = None
            if "eval_count" in response_data or "prompt_eval_count" in response_data:
                usage = {
                    "prompt_tokens": response_data.get("prompt_eval_count", 0),
                    "completion_tokens": response_data.get("eval_count", 0),
                    "total_tokens": (
                        response_data.get("prompt_eval_count", 0) +
                        response_data.get("eval_count", 0)
                    ),
                }

            return ChatResponse(
                content=content,
                model=response_data.get("model", model),
                usage=usage,
                raw_response=response_data,
            )
        except KeyError as e:
            raise OllamaLLMError(
                f"[Ollama] Unexpected response format: missing key {e}"
            ) from e
        except Exception as e:
            if isinstance(e, OllamaLLMError):
                raise
            raise OllamaLLMError(
                f"[Ollama] API call failed: {type(e).__name__}: {e}"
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

        url = f"{self.base_url.rstrip('/')}/api/chat"
        headers = {
            "Content-Type": "application/json",
        }

        # Ollama 用 options.num_predict 而非 max_tokens，模型参数也须放在 options 里
        payload = {
            "model": model,
            "messages": messages,
            "stream": False,  # 关闭流式输出以便同步解析
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }

        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(url, json=payload, headers=headers)

                if response.status_code != 200:
                    error_detail = self._parse_error_response(response)
                    raise OllamaLLMError(
                        f"[Ollama] API error (HTTP {response.status_code}): {error_detail}"
                    )

                return response.json()
        except httpx.TimeoutException as e:
            raise OllamaLLMError(
                f"[Ollama] Request timed out after {self.timeout} seconds. "
                "Consider increasing timeout for larger models or longer responses."
            ) from e
        except httpx.ConnectError as e:
            raise OllamaLLMError(
                "[Ollama] Connection failed. Ensure Ollama is running locally. "
                "Start it with 'ollama serve' command."
            ) from e
        except httpx.RequestError as e:
            raise OllamaLLMError(
                f"[Ollama] Request failed: {type(e).__name__}"
            ) from e

    def _parse_error_response(self, response: Any) -> str:
        """从错误响应中提取错误信息，截断过长内容以避免泄露细节。"""
        try:
            error_data = response.json()
            if "error" in error_data:
                return str(error_data["error"])
            return response.text[:200] if response.text else "Unknown error"
        except Exception:
            return response.text[:200] if response.text else "Unknown error"
