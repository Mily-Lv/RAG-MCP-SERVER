"""BGE（BAAI）本地 embedding 实现：通过 sentence-transformers 本地运行，无需 api_key。

模型仓库：https://huggingface.co/BAAI
"""

from __future__ import annotations

from typing import Any

from src.libs.embedding.base_embedding import BaseEmbedding


class BGEEmbeddingError(RuntimeError):
    """BGE 向量生成失败。"""


class BGEEmbedding(BaseEmbedding):
    """BGE 本地 embedding；无需 api_key，首次使用会从 HuggingFace 下载模型。

    dimensions 未配置时按 MODEL_DIMENSIONS 查表（bge-large/m3 = 1024、base = 768、
    small = 512）；首次摄取后不可再改 —— collection 与向量维度绑定。
    模型采用懒加载，首次 embed() 才真正载入权重。
    """

    # 模型名 -> 默认向量维度
    MODEL_DIMENSIONS = {
        "BAAI/bge-large-zh-v1.5": 1024,
        "BAAI/bge-base-zh-v1.5": 768,
        "BAAI/bge-small-zh-v1.5": 512,
        "BAAI/bge-large-en-v1.5": 1024,
        "BAAI/bge-m3": 1024,
    }

    DEFAULT_MODEL = "BAAI/bge-large-zh-v1.5"
    DEFAULT_DIMENSION = 1024

    def __init__(
        self,
        settings: Any,
        device: str | None = None,
        **kwargs: Any,
    ) -> None:
        """初始化；device 未指定时自动探测 cuda / mps / cpu。"""
        self.model_name = settings.embedding.model

        # 维度：settings > 查表 > 默认值
        self.dimension = getattr(settings.embedding, 'dimensions', None)
        if self.dimension is None:
            self.dimension = self.MODEL_DIMENSIONS.get(self.model_name, self.DEFAULT_DIMENSION)

        # 设备：显式参数 > 自动探测
        self.device = device
        if self.device is None:
            try:
                import torch
                if torch.cuda.is_available():
                    self.device = "cuda"
                elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                    self.device = "mps"
                else:
                    self.device = "cpu"
            except ImportError:
                self.device = "cpu"

        # 懒加载：首次 embed() 时才载入模型权重
        self._model = None
        self._extra_config = kwargs

    def _load_model(self) -> None:
        """首次调用时载入 sentence-transformers 模型，已载入则直接返回。"""
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as e:
                raise BGEEmbeddingError(
                    "sentence-transformers library is required for BGE embedding. "
                    "Install with: pip install sentence-transformers"
                ) from e

            try:
                self._model = SentenceTransformer(self.model_name, device=self.device)
            except Exception as e:
                raise BGEEmbeddingError(
                    f"Failed to load BGE model '{self.model_name}'. "
                    f"Ensure the model name is correct and internet access is available "
                    f"for initial download. Error: {e}"
                ) from e

    def embed(
        self,
        texts: list[str],
        trace: Any | None = None,
        **kwargs: Any,
    ) -> list[list[float]]:
        """批量生成向量；kwargs 可传 batch_size（默认 32）与 normalize（默认 True）。"""
        self.validate_texts(texts)

        # 首次调用时才载入模型
        self._load_model()

        batch_size = kwargs.get("batch_size", 32)
        normalize = kwargs.get("normalize", True)

        try:
            embeddings = self._model.encode(
                texts,
                batch_size=batch_size,
                normalize_embeddings=normalize,
                convert_to_numpy=True,
            )

            # numpy 数组转为可序列化的 list
            return [list(vec) for vec in embeddings]

        except Exception as e:
            raise BGEEmbeddingError(
                f"Failed to generate embeddings with BGE model '{self.model_name}'. "
                f"Error: {type(e).__name__}: {e}"
            ) from e

    def get_dimension(self) -> int:
        """返回本实例的向量维度。"""
        return self.dimension
