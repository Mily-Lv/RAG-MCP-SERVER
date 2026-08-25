"""向量写入器：生成稳定 chunk ID 并幂等写入向量库。"""

import hashlib
from typing import Any

from src.core.settings import Settings
from src.core.types import Chunk
from src.libs.vector_store.vector_store_factory import VectorStoreFactory


class VectorUpserter:
    """把 chunk 与向量幂等写入向量库。

    chunk ID 格式为 {source_path_hash}_{chunk_index:04d}_{content_hash}（各取
    SHA256 前 8 位）：内容不变则 ID 不变，重复摄取覆盖同一条记录而不产生重复；
    内容变化则 ID 变化，天然实现版本区分。
    """

    def __init__(self, settings: Settings, collection_name: str | None = None):
        """创建写入器，collection_name 可覆盖配置中的默认 collection。"""
        self.settings = settings
        kwargs = {}
        if collection_name:
            kwargs['collection_name'] = collection_name
        self.vector_store = VectorStoreFactory.create(settings, **kwargs)

    def upsert(
        self,
        chunks: list[Chunk],
        vectors: list[list[float]],
        trace: Any | None = None,
    ) -> list[str]:
        """写入 chunk 及其向量，返回与输入同序的 chunk ID 列表。"""
        if len(chunks) != len(vectors):
            raise ValueError(
                f"Chunk count ({len(chunks)}) must match vector count ({len(vectors)})"
            )

        if not chunks:
            raise ValueError("Cannot upsert empty chunks list")

        records = []
        chunk_ids = []

        for chunk, vector in zip(chunks, vectors):
            chunk_id = self._generate_chunk_id(chunk)
            chunk_ids.append(chunk_id)

            record = {
                "id": chunk_id,
                "vector": vector,
                "metadata": {
                    **chunk.metadata,
                    "text": chunk.text,  # 检索时需要原文，必须随记录一起存
                    "chunk_id": chunk_id,  # 冗余存一份，便于按元数据过滤
                },
            }
            records.append(record)

        try:
            self.vector_store.upsert(records, trace=trace)
        except Exception as e:
            raise RuntimeError(
                f"Vector store upsert failed: {str(e)}"
            ) from e

        return chunk_ids

    def _generate_chunk_id(self, chunk: Chunk) -> str:
        """由 source_path、chunk_index 与正文内容派生确定性 chunk ID。"""
        if "source_path" not in chunk.metadata:
            raise ValueError("Chunk metadata must contain 'source_path'")
        if "chunk_index" not in chunk.metadata:
            raise ValueError("Chunk metadata must contain 'chunk_index'")

        source_path = chunk.metadata["source_path"]
        chunk_index = chunk.metadata["chunk_index"]

        source_hash = hashlib.sha256(source_path.encode("utf-8")).hexdigest()[:8]
        content_hash = hashlib.sha256(chunk.text.encode("utf-8")).hexdigest()[:8]

        chunk_id = f"{source_hash}_{chunk_index:04d}_{content_hash}"

        return chunk_id

    def upsert_batch(
        self,
        batches: list[tuple[list[Chunk], list[list[float]]]],
        trace: Any | None = None,
    ) -> list[str]:
        """展平多批 (chunks, vectors) 后一次写入，减少向量库往返并保持顺序。"""
        all_chunks = []
        all_vectors = []

        for chunks, vectors in batches:
            all_chunks.extend(chunks)
            all_vectors.extend(vectors)

        return self.upsert(all_chunks, all_vectors, trace=trace)
