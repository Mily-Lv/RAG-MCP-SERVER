"""Dense 编码器：将 chunk 文本转为向量。"""

from typing import Any

from src.core.types import Chunk
from src.libs.embedding.base_embedding import BaseEmbedding


class DenseEncoder:
    """通过 BaseEmbedding provider 将 chunk 编码为 dense 向量。

    无内部状态；输出向量与输入 chunk 严格同序同长。
    """

    def __init__(
        self,
        embedding: BaseEmbedding,
        batch_size: int = 100,
    ):
        """初始化编码器，batch_size 为单次 API 调用的 chunk 数。"""
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")

        self.embedding = embedding
        self.batch_size = batch_size

    def encode(
        self,
        chunks: list[Chunk],
        trace: Any | None = None,
    ) -> list[list[float]]:
        """按 batch_size 分批编码 chunk，返回与输入同序的向量列表。"""
        if not chunks:
            raise ValueError("Cannot encode empty chunks list")

        texts = [chunk.text for chunk in chunks]

        for i, text in enumerate(texts):
            if not text or not text.strip():
                raise ValueError(
                    f"Chunk at index {i} (id={chunks[i].id}) has empty or whitespace-only text"
                )

        all_vectors: list[list[float]] = []

        for batch_start in range(0, len(texts), self.batch_size):
            batch_end = min(batch_start + self.batch_size, len(texts))
            batch_texts = texts[batch_start:batch_end]

            try:
                batch_vectors = self.embedding.embed(
                    texts=batch_texts,
                    trace=trace,
                )

                # provider 返回数量不匹配会让 chunk 与向量错位，必须当场失败
                if len(batch_vectors) != len(batch_texts):
                    raise RuntimeError(
                        f"Embedding provider returned {len(batch_vectors)} vectors "
                        f"for {len(batch_texts)} texts in batch {batch_start}-{batch_end}"
                    )

                all_vectors.extend(batch_vectors)

            except Exception as e:
                raise RuntimeError(
                    f"Failed to encode batch {batch_start}-{batch_end}: {str(e)}"
                ) from e

        if len(all_vectors) != len(chunks):
            raise RuntimeError(
                f"Vector count mismatch: got {len(all_vectors)} vectors "
                f"for {len(chunks)} chunks"
            )

        # 维度不一致要提前拦下：写入 Chroma 时才暴露会留下半成品 collection
        if all_vectors:
            expected_dim = len(all_vectors[0])
            for i, vec in enumerate(all_vectors):
                if len(vec) != expected_dim:
                    raise RuntimeError(
                        f"Inconsistent vector dimensions: vector {i} has "
                        f"{len(vec)} dimensions, expected {expected_dim}"
                    )

        return all_vectors

    def get_batch_count(self, num_chunks: int) -> int:
        """返回编码 num_chunks 个 chunk 所需的批数。"""
        if num_chunks <= 0:
            return 0
        return (num_chunks + self.batch_size - 1) // self.batch_size
