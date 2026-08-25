"""DataService：数据浏览页的只读门面，屏蔽 DocumentManager / ChromaStore / ImageStorage 的细节。"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


class DataService:
    """只读访问已摄取的文档、chunk 与图片。

    存储对象在首次调用时才创建，单纯 import 本模块零开销。
    """

    def __init__(self) -> None:
        self._manager: Any = None
        self._chroma: Any = None
        self._images: Any = None
        self._current_collection: str = ""

    # Lazy initialisation

    def _ensure_stores(self, collection: str | None = None) -> None:
        """首次使用时创建存储对象；请求的 collection 与当前不同时重建 ChromaStore。"""
        target_collection = collection or "default"

        if (
            self._manager is not None
            and self._current_collection == target_collection
        ):
            return

        from src.core.settings import load_settings, resolve_path
        from src.ingestion.document_manager import DocumentManager
        from src.ingestion.storage.bm25_indexer import BM25Indexer
        from src.ingestion.storage.image_storage import ImageStorage
        from src.libs.loader.file_integrity import SQLiteIntegrityChecker
        from src.libs.vector_store.vector_store_factory import VectorStoreFactory

        settings = load_settings()

        chroma = VectorStoreFactory.create(
            settings, collection_name=target_collection
        )
        bm25 = BM25Indexer(index_dir=str(resolve_path(f"data/db/bm25/{target_collection}")))
        images = ImageStorage(
            db_path=str(resolve_path("data/db/image_index.db")),
            images_root=str(resolve_path("data/images")),
        )
        integrity = SQLiteIntegrityChecker(
            db_path=str(resolve_path("data/db/ingestion_history.db"))
        )

        self._chroma = chroma
        self._images = images
        self._manager = DocumentManager(chroma, bm25, images, integrity)
        self._current_collection = target_collection

    def list_collections(self) -> list[str]:
        """返回所有可用的 Chroma collection 名。"""
        try:
            from src.core.settings import load_settings, resolve_path
            from src.libs.vector_store.chroma_client import create_persistent_client

            settings = load_settings()
            persist_dir = str(
                resolve_path(settings.vector_store.persist_directory)
            )
            client = create_persistent_client(persist_dir)
            return sorted(c.name for c in client.list_collections())
        except Exception as exc:
            logger.warning("Failed to list collections: %s", exc)
            return ["default"]

    def list_documents(
        self, collection: str | None = None
    ) -> list[dict[str, Any]]:
        """返回已摄取文档列表，元素为 dict：source_path / source_hash / collection /
        chunk_count / image_count / processed_at。
        """
        self._ensure_stores(collection)
        from dataclasses import asdict

        docs = self._manager.list_documents(collection)
        return [asdict(d) for d in docs]

    def get_document_detail(
        self, doc_id: str, collection: str | None = None
    ) -> dict[str, Any] | None:
        """返回文档详情 dict，不存在时返回 None。"""
        self._ensure_stores(collection)
        from dataclasses import asdict

        detail = self._manager.get_document_detail(doc_id)
        if detail is None:
            return None
        return asdict(detail)

    def get_chunks(
        self, source_hash: str, collection: str | None = None
    ) -> list[dict[str, Any]]:
        """从 Chroma 取出属于 source_hash 的 chunk，每项含 id / text / metadata。"""
        self._ensure_stores(collection)
        try:
            results = self._chroma.collection.get(
                where={"doc_hash": source_hash},
                include=["documents", "metadatas"],
            )
            chunks: list[dict[str, Any]] = []
            ids = results.get("ids", [])
            docs = results.get("documents", [])
            metas = results.get("metadatas", [])
            for i, cid in enumerate(ids):
                chunks.append(
                    {
                        "id": cid,
                        "text": docs[i] if docs else "",
                        "metadata": metas[i] if metas else {},
                    }
                )
            return chunks
        except Exception as exc:
            logger.warning("Failed to get chunks for %s: %s", source_hash, exc)
            return []

    def get_images(
        self, source_hash: str, collection: str | None = None
    ) -> list[dict[str, Any]]:
        """返回某文档的图片记录。"""
        self._ensure_stores(collection)
        try:
            return self._images.list_images(doc_hash=source_hash)
        except Exception as exc:
            logger.warning("Failed to get images for %s: %s", source_hash, exc)
            return []

    def delete_document(
        self,
        source_path: str,
        collection: str | None = None,
        source_hash: str | None = None,
    ) -> Any:
        """删除文档，返回 DocumentManager 的 DeleteResult。"""
        self._ensure_stores(collection)
        return self._manager.delete_document(
            source_path,
            collection or "default",
            source_hash=source_hash,
        )

    def get_collection_stats(
        self, collection: str | None = None
    ) -> dict[str, Any]:
        """返回 collection 聚合统计。"""
        self._ensure_stores(collection)
        from dataclasses import asdict

        stats = self._manager.get_collection_stats(collection)
        return asdict(stats)

    def reset_all(self) -> dict[str, Any]:
        """清空全部数据：Chroma collection、BM25 索引、图片、摄取历史与 trace 日志。

        每一步单独捕异常并记入 summary["errors"]，单一环节失败不阻止其余清理。
        """
        import shutil

        from src.core.settings import load_settings, resolve_path
        from src.libs.vector_store.chroma_client import create_persistent_client

        summary: dict[str, Any] = {
            "collections_deleted": 0,
            "bm25_cleared": False,
            "images_cleared": False,
            "integrity_cleared": False,
            "traces_cleared": False,
            "errors": [],
        }

        settings = load_settings()

        # 1. 删除全部 Chroma collection
        try:
            persist_dir = str(resolve_path(settings.vector_store.persist_directory))
            client = create_persistent_client(persist_dir)
            colls = client.list_collections()
            for c in colls:
                client.delete_collection(c.name)
                summary["collections_deleted"] += 1
        except Exception as exc:
            summary["errors"].append(f"ChromaDB: {exc}")

        # 2. 整目录删除 BM25 索引后重建
        try:
            bm25_dir = resolve_path("data/db/bm25")
            if bm25_dir.exists():
                shutil.rmtree(bm25_dir)
                bm25_dir.mkdir(parents=True, exist_ok=True)
            summary["bm25_cleared"] = True
        except Exception as exc:
            summary["errors"].append(f"BM25: {exc}")

        # 3. 清理图片存储（SQLite 索引 + 图片文件）
        try:
            img_db = resolve_path("data/db/image_index.db")
            if img_db.exists():
                img_db.unlink()
            img_dir = resolve_path("data/images")
            if img_dir.exists():
                shutil.rmtree(img_dir)
                img_dir.mkdir(parents=True, exist_ok=True)
            summary["images_cleared"] = True
        except Exception as exc:
            summary["errors"].append(f"Images: {exc}")

        # 4. 删除摄取历史库
        try:
            integrity_db = resolve_path("data/db/ingestion_history.db")
            if integrity_db.exists():
                integrity_db.unlink()
            summary["integrity_cleared"] = True
        except Exception as exc:
            summary["errors"].append(f"Integrity: {exc}")

        # 5. 删除 trace 日志
        try:
            traces_file = resolve_path("logs/traces.jsonl")
            if traces_file.exists():
                traces_file.unlink()
            summary["traces_cleared"] = True
        except Exception as exc:
            summary["errors"].append(f"Traces: {exc}")

        # 重置内部句柄，下次调用重新初始化
        self._manager = None
        self._chroma = None
        self._images = None
        self._current_collection = ""

        return summary
