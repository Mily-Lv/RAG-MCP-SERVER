"""VectorStore 提供者的抽象基类，供 Chroma / Qdrant / Milvus 等后端通过配置互换。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseVectorStore(ABC):
    """向量存储接口：子类必须实现 upsert() 与 query()。

    upsert() 必须幂等：同一 id 重复写入应得到相同的最终状态。
    """

    @abstractmethod
    def upsert(
        self,
        records: list[dict[str, Any]],
        trace: Any | None = None,
        **kwargs: Any,
    ) -> None:
        """写入或更新记录（同一 id 重复调用幂等）。

        Args:
            records: 待写入记录，每条含 'id'、'vector'，以及可选的 'metadata'。
            trace: 可选 TraceContext。
            **kwargs: 各 provider 特有参数。

        Raises:
            ValueError: records 为空或包含非法条目。
            RuntimeError: 存储写入失败。
        """
        pass

    @abstractmethod
    def query(
        self,
        vector: list[float],
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
        trace: Any | None = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """向量相似度检索。

        Args:
            vector: 查询向量。
            top_k: 最多返回条数。
            filters: 可选元数据过滤，如 {'source': 'doc1.pdf'}。
            trace: 可选 TraceContext。
            **kwargs: 各 provider 特有参数。

        Returns:
            按相似度降序的记录列表，每条含 'id'、'score'（越大越相似）、'metadata'，
            可选包含 'vector'。

        Raises:
            ValueError: vector 为空或 top_k 非法。
            RuntimeError: 查询失败。
        """
        pass

    def validate_records(self, records: list[dict[str, Any]]) -> None:
        """写入前校验记录：非空、为 dict、带非空 'id' 与 'vector'。"""
        if not records:
            raise ValueError("Records list cannot be empty")

        for i, record in enumerate(records):
            if not isinstance(record, dict):
                raise ValueError(
                    f"Record at index {i} is not a dict (type: {type(record).__name__})"
                )

            if 'id' not in record:
                raise ValueError(f"Record at index {i} is missing required field: 'id'")
            if 'vector' not in record:
                raise ValueError(f"Record at index {i} is missing required field: 'vector'")

            vector = record['vector']
            if not isinstance(vector, (list, tuple)):
                raise ValueError(
                    f"Record at index {i} has invalid vector type: {type(vector).__name__}. "
                    "Expected list or tuple of floats."
                )

            if not vector:
                raise ValueError(f"Record at index {i} has empty vector")

    def validate_query_vector(self, vector: list[float], top_k: int) -> None:
        """校验查询参数：vector 非空序列、top_k 为正整数。"""
        if not isinstance(vector, (list, tuple)):
            raise ValueError(
                f"Query vector must be a list or tuple, got {type(vector).__name__}"
            )

        if not vector:
            raise ValueError("Query vector cannot be empty")

        if not isinstance(top_k, int) or top_k <= 0:
            raise ValueError(f"top_k must be a positive integer, got {top_k}")

    def delete(
        self,
        ids: list[str],
        trace: Any | None = None,
        **kwargs: Any,
    ) -> None:
        """按 id 删除记录。可选能力，不支持的 provider 应抛 NotImplementedError。"""
        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement delete() method. "
            "This operation is optional and provider-dependent."
        )

    def clear(
        self,
        collection_name: str | None = None,
        trace: Any | None = None,
        **kwargs: Any,
    ) -> None:
        """清空整个 collection。主要用于测试与开发，生产环境谨慎使用。"""
        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement clear() method. "
            "This operation is optional and primarily for testing."
        )

    def get_by_ids(
        self,
        ids: list[str],
        trace: Any | None = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """按 id 批量取回记录，混合检索必需：BM25 只返回 id 与分数，
        需要从向量存储补齐 text 与 metadata。

        Returns:
            与输入 ids 同序的记录列表，每条含 'id'、'text'、'metadata'；
            id 不存在时对应位置返回空字典（不会错位）。
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement get_by_ids() method. "
            "This operation is required for SparseRetriever support."
        )

    # ── 生命周期 ───────────────────────────────────────────

    def close(self) -> None:
        """释放存储持有的资源（文件、套接字、客户端）。

        默认为空操作，无状态后端无需实现。持有操作系统文件句柄的后端必须重写：
        在 Windows 上未释放的句柄会导致磁盘目录无法删除，从而破坏临时目录清理
        以及任何“删索引重建”的维护流程。
        """
        return None

    def __enter__(self) -> BaseVectorStore:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
