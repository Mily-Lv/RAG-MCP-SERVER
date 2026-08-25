"""基于 ChromaDB 的 VectorStore 实现（本地优先、持久化）。"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

try:
    # 仅作为可用性探测导入；实际客户端构建在 chroma_client.create_persistent_client()
    import chromadb  # noqa: F401
    CHROMADB_AVAILABLE = True
except ImportError:
    CHROMADB_AVAILABLE = False

from src.core.settings import resolve_path
from src.libs.vector_store.base_vector_store import BaseVectorStore
from src.libs.vector_store.chroma_client import create_persistent_client

if TYPE_CHECKING:
    from src.core.settings import Settings

logger = logging.getLogger(__name__)


class ChromaStore(BaseVectorStore):
    """ChromaDB 向量存储：本地持久化，支持 upsert / query / 元数据过滤。

    相同 id 的 upsert 会覆盖旧记录，因此重复摄取幂等、不产生脏数据。
    """

    def __init__(self, settings: Settings, **kwargs: Any) -> None:
        """初始化 ChromaStore，kwargs 可覆盖 collection_name 与 persist_directory。"""
        if not CHROMADB_AVAILABLE:
            raise ImportError(
                "chromadb package is required for ChromaStore. "
                "Install it with: pip install chromadb"
            )

        try:
            vector_store_config = settings.vector_store
        except AttributeError as e:
            raise ValueError(
                "Missing required configuration: settings.vector_store. "
                "Please ensure 'vector_store' section exists in settings.yaml"
            ) from e

        self.collection_name = kwargs.get(
            'collection_name',
            getattr(vector_store_config, 'collection_name', 'knowledge_hub')
        )

        persist_dir_str = kwargs.get(
            'persist_directory',
            getattr(vector_store_config, 'persist_directory', './data/db/chroma')
        )
        self.persist_directory = resolve_path(persist_dir_str)

        self.persist_directory.mkdir(parents=True, exist_ok=True)

        logger.info(
            f"Initializing ChromaStore: collection='{self.collection_name}', "
            f"persist_directory='{self.persist_directory}'"
        )

        # 通过 create_persistent_client() 串行化构建：并发构建 PersistentClient
        # 会破坏 ChromaDB 的共享 System 缓存
        self.client = create_persistent_client(self.persist_directory)

        try:
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}  # 余弦相似度
            )
        except Exception as e:
            raise RuntimeError(
                f"Failed to get or create collection '{self.collection_name}': {e}"
            ) from e

        logger.info(
            f"ChromaStore initialized successfully. "
            f"Collection count: {self.collection.count()}"
        )

    def upsert(
        self,
        records: list[dict[str, Any]],
        trace: Any | None = None,
        **kwargs: Any,
    ) -> None:
        """写入或更新记录（同一 id 幂等覆盖）。"""
        self.validate_records(records)

        ids = []
        embeddings = []
        metadatas = []
        documents = []  # ChromaDB 必需字段

        for record in records:
            ids.append(str(record['id']))
            embeddings.append(record['vector'])

            metadata = record.get('metadata', {})
            # ChromaDB 只接受 str / int / float / bool 类型的元数据值
            sanitized_metadata = self._sanitize_metadata(metadata)

            # ChromaDB 不接受空元数据字典，需要占位键
            if not sanitized_metadata:
                sanitized_metadata = {'_placeholder': 'true'}

            metadatas.append(sanitized_metadata)

            document = metadata.get('text', record['id'])
            documents.append(str(document))

        try:
            self.collection.upsert(
                ids=ids,
                embeddings=embeddings,
                metadatas=metadatas,
                documents=documents,
            )
            logger.debug(f"Successfully upserted {len(records)} records to ChromaDB")
        except Exception as e:
            raise RuntimeError(
                f"Failed to upsert {len(records)} records to ChromaDB: {e}"
            ) from e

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
            **kwargs: Chroma 不使用。

        Returns:
            按相似度降序的记录，含 'id'、'score'（1.0 为完全相同）、'text'、'metadata'。
        """
        self.validate_query_vector(vector, top_k)

        where_clause = self._build_where_clause(filters) if filters else None

        try:
            results = self.collection.query(
                query_embeddings=[vector],
                n_results=top_k,
                where=where_clause,
                include=["metadatas", "distances", "documents"]
            )
        except Exception as e:
            raise RuntimeError(
                f"Failed to query ChromaDB with top_k={top_k}: {e}"
            ) from e

        # ChromaDB 返回嵌套列表（[[id1, id2, ...]]），此处拉平为标准格式
        output = []

        if results and results['ids'] and results['ids'][0]:
            ids = results['ids'][0]
            distances = results['distances'][0] if 'distances' in results else [0.0] * len(ids)
            metadatas = results['metadatas'][0] if 'metadatas' in results else [{}] * len(ids)
            documents = results['documents'][0] if 'documents' in results else [''] * len(ids)

            for i, record_id in enumerate(ids):
                # Chroma 返回余弦距离（0=相同，2=相反），换算为相似度 1 - d/2
                distance = distances[i]
                score = 1.0 - (distance / 2.0)

                output.append({
                    'id': record_id,
                    'score': max(0.0, score),  # 限制在 [0, 1]
                    'text': documents[i] if documents[i] else '',
                    'metadata': metadatas[i] if metadatas[i] else {}
                })

        logger.debug(f"Query returned {len(output)} results")
        return output

    def delete(
        self,
        ids: list[str],
        trace: Any | None = None,
        **kwargs: Any,
    ) -> None:
        """按 id 删除记录。"""
        if not ids:
            raise ValueError("IDs list cannot be empty")

        try:
            self.collection.delete(ids=[str(id_) for id_ in ids])
            logger.debug(f"Successfully deleted {len(ids)} records from ChromaDB")
        except Exception as e:
            raise RuntimeError(
                f"Failed to delete {len(ids)} records from ChromaDB: {e}"
            ) from e

    def clear(
        self,
        collection_name: str | None = None,
        trace: Any | None = None,
        **kwargs: Any,
    ) -> None:
        """清空 collection；collection_name 为 None 时清当前 collection。"""
        try:
            target_collection = collection_name or self.collection_name

            # Chroma 没有 truncate，删掉再建是清空的最快方式
            self.client.delete_collection(name=target_collection)
            self.collection = self.client.get_or_create_collection(
                name=target_collection,
                metadata={"hnsw:space": "cosine"}
            )
            logger.info(f"Successfully cleared collection '{target_collection}'")
        except Exception as e:
            raise RuntimeError(
                f"Failed to clear collection '{collection_name or self.collection_name}': {e}"
            ) from e

    def delete_by_metadata(
        self,
        filter_dict: dict[str, Any],
        trace: Any | None = None,
    ) -> int:
        """按元数据过滤删除记录，返回删除条数。"""
        if not filter_dict:
            raise ValueError("filter_dict cannot be empty")

        try:
            where = self._build_where_clause(filter_dict)
            # Chroma 不支持按 where 直接 delete 并回报条数，先查 id 再删
            results = self.collection.get(where=where, include=[])
            matching_ids = results.get("ids", [])

            if not matching_ids:
                logger.debug(f"delete_by_metadata: no records matched {filter_dict}")
                return 0

            self.collection.delete(ids=matching_ids)
            logger.info(
                f"delete_by_metadata: deleted {len(matching_ids)} records "
                f"matching {filter_dict}"
            )
            return len(matching_ids)
        except Exception as e:
            raise RuntimeError(
                f"Failed to delete by metadata {filter_dict}: {e}"
            ) from e

    def _sanitize_metadata(self, metadata: dict[str, Any]) -> dict[str, Any]:
        """将元数据值转为 ChromaDB 接受的 str / int / float / bool。

        None 直接丢弃，list / tuple 拼为逗号分隔字符串，其余类型退回 str()。
        """
        sanitized = {}
        for key, value in metadata.items():
            if isinstance(value, (str, int, float, bool)):
                sanitized[key] = value
            elif value is None:
                continue
            elif isinstance(value, (list, tuple)):
                sanitized[key] = ",".join(str(v) for v in value)
            else:
                sanitized[key] = str(value)

        return sanitized

    def _build_where_clause(self, filters: dict[str, Any]) -> dict[str, Any]:
        """将标准过滤字典转为 ChromaDB 的 where 子句。

        目前只处理等值匹配；值本身已是 Chroma 算子形式（如 {'$gt': 0.5}）时直接透传。
        """
        where = {}
        for key, value in filters.items():
            if isinstance(value, dict):
                where[key] = value
            else:
                where[key] = value

        return where

    def get_collection_stats(self) -> dict[str, Any]:
        """返回当前 collection 的 count / name / metadata。"""
        return {
            'count': self.collection.count(),
            'name': self.collection_name,
            'metadata': self.collection.metadata
        }

    def get_by_ids(
        self,
        ids: list[str],
        trace: Any | None = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """按 id 批量取回记录，供 SparseRetriever 为 BM25 命中的 chunk 补齐 text 与 metadata。

        Returns:
            与输入 ids 同序的记录列表；id 不存在时对应位置为空字典（不会错位）。
        """
        if not ids:
            raise ValueError("IDs list cannot be empty")

        str_ids = [str(id_) for id_ in ids]

        try:
            results = self.collection.get(
                ids=str_ids,
                include=["metadatas", "documents"]
            )
        except Exception as e:
            raise RuntimeError(
                f"Failed to get records by IDs from ChromaDB: {e}"
            ) from e

        # Chroma 不保证返回顺序与请求顺序一致，先建索引再按输入顺序重组
        id_to_result: dict[str, dict[str, Any]] = {}

        if results and results.get('ids'):
            result_ids = results['ids']
            documents = results.get('documents', [None] * len(result_ids))
            metadatas = results.get('metadatas', [{}] * len(result_ids))

            for i, record_id in enumerate(result_ids):
                id_to_result[record_id] = {
                    'id': record_id,
                    'text': documents[i] if documents and documents[i] else '',
                    'metadata': metadatas[i] if metadatas and metadatas[i] else {}
                }

        # 按输入 ids 的顺序返回，缺失位置用空字典占位
        output = []
        for id_ in str_ids:
            if id_ in id_to_result:
                output.append(id_to_result[id_])
            else:
                output.append({})

        logger.debug(f"Retrieved {len([r for r in output if r])} of {len(ids)} records by IDs")
        return output

    # ── 生命周期 ───────────────────────────────────────────

    def close(self) -> None:
        """释放 ChromaDB 客户端的文件句柄。

        ``PersistentClient`` 会在进程生命周期内持续打开 ``chroma.sqlite3`` 与 HNSW
        ``data_level0.bin`` 分段文件。在 Windows 上这些句柄会使持久化目录无法删除
        （``PermissionError: [WinError 32]``），从而破坏测试临时目录清理以及任何
        “删索引重新摄取”的流程。

        幂等：重复调用或在初始化失败后调用都安全；调用后该实例不得再用于查询。
        """
        client = getattr(self, "client", None)
        if client is None:
            return

        # chromadb >= 0.5 提供 close()，旧版本仅有共享系统缓存。两者都尝试，
        # 之后无论如何都丢弃引用，避免 collection 句柄复活客户端
        for method_name in ("close", "clear_system_cache"):
            method = getattr(client, method_name, None)
            if method is None:
                continue
            try:
                method()
            except Exception as e:  # pragma: no cover - backend-specific cleanup
                logger.debug(f"ChromaStore.close(): {method_name}() failed: {e}")

        self.collection = None
        self.client = None
        logger.debug(f"ChromaStore closed: collection='{self.collection_name}'")
