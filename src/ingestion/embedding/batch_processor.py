"""批处理器：编排 dense 与 sparse 编码，分批驱动并收集耗时指标。"""

import time
from dataclasses import dataclass
from typing import Any

from src.core.types import Chunk
from src.ingestion.embedding.dense_encoder import DenseEncoder
from src.ingestion.embedding.sparse_encoder import SparseEncoder


@dataclass
class BatchResult:
    """批处理结果：编码产物加批次数、耗时与成功/失败 chunk 数。"""
    dense_vectors: list[list[float]]
    sparse_stats: list[dict[str, Any]]
    batch_count: int
    total_time: float
    successful_chunks: int
    failed_chunks: int


class BatchProcessor:
    """把 chunk 分批送入两个编码器，输出顺序与输入一致。

    单批失败只计入 failed_chunks 并继续处理后续批次，不中断整条流水线。
    """

    def __init__(
        self,
        dense_encoder: DenseEncoder,
        sparse_encoder: SparseEncoder,
        batch_size: int = 100,
    ):
        """初始化批处理器。"""
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")

        self.dense_encoder = dense_encoder
        self.sparse_encoder = sparse_encoder
        self.batch_size = batch_size

    def process(
        self,
        chunks: list[Chunk],
        trace: Any | None = None,
    ) -> BatchResult:
        """分批执行 dense 与 sparse 编码，按批与整体写入 trace。"""
        if not chunks:
            raise ValueError("Cannot process empty chunks list")

        start_time = time.time()

        batches = self._create_batches(chunks)
        batch_count = len(batches)

        dense_vectors: list[list[float]] = []
        sparse_stats: list[dict[str, Any]] = []
        successful_chunks = 0
        failed_chunks = 0

        for batch_idx, batch in enumerate(batches):
            batch_start = time.time()

            try:
                batch_dense = self.dense_encoder.encode(batch, trace=trace)
                dense_vectors.extend(batch_dense)

                batch_sparse = self.sparse_encoder.encode(batch, trace=trace)
                sparse_stats.extend(batch_sparse)

                successful_chunks += len(batch)

            except Exception as e:
                # 记录失败后继续跑剩余批次，避免一次 API 抖动废掉整次摄取
                failed_chunks += len(batch)
                if trace:
                    trace.record_stage(
                        f"batch_{batch_idx}_error",
                        {"error": str(e), "batch_size": len(batch)}
                    )

            batch_duration = time.time() - batch_start

            if trace:
                trace.record_stage(
                    f"batch_{batch_idx}",
                    {
                        "batch_size": len(batch),
                        "duration_seconds": batch_duration,
                        "chunks_processed": len(batch)
                    }
                )

        total_time = time.time() - start_time

        if trace:
            trace.record_stage(
                "batch_processing",
                {
                    "total_chunks": len(chunks),
                    "batch_count": batch_count,
                    "batch_size": self.batch_size,
                    "successful_chunks": successful_chunks,
                    "failed_chunks": failed_chunks,
                    "total_time_seconds": total_time
                }
            )

        return BatchResult(
            dense_vectors=dense_vectors,
            sparse_stats=sparse_stats,
            batch_count=batch_count,
            total_time=total_time,
            successful_chunks=successful_chunks,
            failed_chunks=failed_chunks
        )

    def _create_batches(self, chunks: list[Chunk]) -> list[list[Chunk]]:
        """按 batch_size 顺序切分 chunk，保持原有顺序。"""
        batches = []
        for i in range(0, len(chunks), self.batch_size):
            batch = chunks[i:i + self.batch_size]
            batches.append(batch)
        return batches

    def get_batch_count(self, total_chunks: int) -> int:
        """返回处理 total_chunks 个 chunk 将产生的批数。"""
        if total_chunks <= 0:
            return 0
        return (total_chunks + self.batch_size - 1) // self.batch_size
