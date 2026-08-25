"""Ollama 本地 embedding 实现：无需 api_key，默认访问 http://localhost:11434。"""

from __future__ import annotations

import os
from typing import Any

from src.libs.embedding.base_embedding import BaseEmbedding


class OllamaEmbeddingError(RuntimeError):
    """Ollama embeddings 接口调用失败；错误信息不暴露内部 URL。"""


class OllamaEmbedding(BaseEmbedding):
    """Ollama 本地 embedding；无需 api_key，base_url 默认 http://localhost:11434。

    Ollama 的 /api/embeddings 每次只接受一个 prompt，所以批量请求只能逐条循环。
    dimensions 默认 768（nomic-embed-text），mxbai-embed-large 为 1024，需与模型匹配；
    首次摄取后不可再改 —— collection 与向量维度绑定。
    """

    DEFAULT_BASE_URL = "http://localhost:11434"
    DEFAULT_TIMEOUT = 120.0  # 本地推理较慢，超时需比云端更宽松
    DEFAULT_DIMENSION = 768  # nomic-embed-text 等常见本地模型的维度

    def __init__(
        self,
        settings: Any,
        base_url: str | None = None,
        timeout: float | None = None,
        **kwargs: Any,
    ) -> None:
        """初始化；base_url 优先级为显式参数 > OLLAMA_BASE_URL 环境变量 > 默认值。"""
        self.model = settings.embedding.model

        self.base_url = (
            base_url
            or os.environ.get("OLLAMA_BASE_URL")
            or self.DEFAULT_BASE_URL
        )

        self.timeout = timeout or self.DEFAULT_TIMEOUT

        self.dimension = getattr(settings.embedding, 'dimensions', self.DEFAULT_DIMENSION)

        self._extra_config = kwargs

    def embed(
        self,
        texts: list[str],
        trace: Any | None = None,
        **kwargs: Any,
    ) -> list[list[float]]:
        """批量生成向量；Ollama 接口不支持批量，此处逐条请求并按输入顺序拼接。"""
        self.validate_texts(texts)

        try:
            import httpx
        except ImportError as e:
            raise OllamaEmbeddingError(
                "httpx library is required for Ollama Embedding. "
                "Install with: pip install httpx"
            ) from e

        # 准备请求
        url = f"{self.base_url}/api/embeddings"

        embeddings: list[list[float]] = []

        # Ollama 的 embeddings 接口每次只接受单个 prompt
        for text in texts:
            payload = {
                "model": self.model,
                "prompt": text,
            }

            try:
                with httpx.Client(timeout=self.timeout) as client:
                    response = client.post(url, json=payload)
                    response.raise_for_status()

                    result = response.json()

                    if "embedding" not in result:
                        raise OllamaEmbeddingError(
                            f"Unexpected response format from Ollama API. "
                            f"Expected 'embedding' field but got: {list(result.keys())}"
                        )

                    embeddings.append(result["embedding"])

            except httpx.HTTPStatusError as e:
                raise OllamaEmbeddingError(
                    f"Ollama API request failed with status {e.response.status_code}. "
                    f"Ensure Ollama is running and model '{self.model}' is available."
                ) from e
            except httpx.ConnectError as e:
                raise OllamaEmbeddingError(
                    f"Failed to connect to Ollama server at {self.base_url}. "
                    f"Ensure Ollama is running (try: ollama serve)"
                ) from e
            except httpx.TimeoutException as e:
                raise OllamaEmbeddingError(
                    f"Ollama API request timed out after {self.timeout}s. "
                    f"The model may be loading or the request is too large."
                ) from e
            except httpx.RequestError as e:
                raise OllamaEmbeddingError(
                    f"Ollama API request failed: {str(e)}"
                ) from e
            except (KeyError, ValueError, TypeError) as e:
                raise OllamaEmbeddingError(
                    f"Failed to parse Ollama API response: {str(e)}"
                ) from e

        return embeddings

    def get_dimension(self) -> int:
        """返回本实例配置的向量维度（实际维度由模型决定，需保持一致）。"""
        return self.dimension
