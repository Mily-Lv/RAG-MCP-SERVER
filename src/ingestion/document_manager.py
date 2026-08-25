"""跳存储的文档生命周期管理（Chroma / BM25 / 图片 / 摄取历史）。

一次删除级联四个存储；单个存储失败只记入 errors，不阻止其余存储的清理。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class DocumentInfo:
    """已摄取文档的概要信息。"""

    source_path: str
    source_hash: str
    collection: str | None = None
    chunk_count: int = 0
    image_count: int = 0
    processed_at: str | None = None


@dataclass
class DocumentDetail(DocumentInfo):
    """概要信息加上具体的 chunk ID 与图片 ID。"""

    chunk_ids: list[str] = field(default_factory=list)
    image_ids: list[str] = field(default_factory=list)


@dataclass
class DeleteResult:
    """delete_document 的执行结果。"""

    success: bool
    chunks_deleted: int = 0
    bm25_removed: bool = False
    images_deleted: int = 0
    integrity_removed: bool = False
    errors: list[str] = field(default_factory=list)


@dataclass
class CollectionStats:
    """collection 级别的聚合统计。"""

    collection: str | None = None
    document_count: int = 0
    chunk_count: int = 0
    image_count: int = 0


class DocumentManager:
    """协调四个存储后端的文档生命周期。

    文档统一以 source_hash（文件内容 SHA256）标识；list / stats / detail 只读。
    """

    def __init__(
        self,
        chroma_store: Any,
        bm25_indexer: Any,
        image_storage: Any,
        file_integrity: Any,
    ) -> None:
        self.chroma = chroma_store
        self.bm25 = bm25_indexer
        self.images = image_storage
        self.integrity = file_integrity

    def list_documents(
        self, collection: str | None = None
    ) -> list[DocumentInfo]:
        """列出已摄取文档，并补上 Chroma 与图片存储中的计数。"""
        records = self.integrity.list_processed(collection)

        docs: list[DocumentInfo] = []
        for rec in records:
            source_hash = rec["file_hash"]
            source_path = rec["file_path"]
            coll = rec.get("collection")

            chunk_count = self._count_chunks(source_hash)

            image_count = self._count_images(source_hash)

            docs.append(
                DocumentInfo(
                    source_path=source_path,
                    source_hash=source_hash,
                    collection=coll,
                    chunk_count=chunk_count,
                    image_count=image_count,
                    processed_at=rec.get("processed_at"),
                )
            )

        return docs

    def get_document_detail(self, doc_id: str) -> DocumentDetail | None:
        """按 source_hash 查单个文档详情，未找到返回 None。"""
        all_records = self.integrity.list_processed()
        record = None
        for rec in all_records:
            if rec["file_hash"] == doc_id:
                record = rec
                break

        if record is None:
            return None

        source_hash = record["file_hash"]

        chunk_ids = self._get_chunk_ids(source_hash)

        image_ids = self._get_image_ids(source_hash)

        return DocumentDetail(
            source_path=record["file_path"],
            source_hash=source_hash,
            collection=record.get("collection"),
            chunk_count=len(chunk_ids),
            image_count=len(image_ids),
            processed_at=record.get("processed_at"),
            chunk_ids=chunk_ids,
            image_ids=image_ids,
        )

    def delete_document(
        self,
        source_path: str,
        collection: str = "default",
        source_hash: str | None = None,
    ) -> DeleteResult:
        """从四个存储中删除同一文档。

        source_hash 未传时先读文件计算，文件已不在则回退到按路径查摄取历史；
        任一存储失败只记入 errors 并继续清理其余存储。
        """
        result = DeleteResult(success=True)

        if source_hash is None:
            try:
                source_hash = self.integrity.compute_sha256(source_path)
            except Exception as e:
                source_hash = self._hash_from_path(source_path)
                if source_hash is None:
                    result.success = False
                    result.errors.append(f"Cannot identify document: {e}")
                    return result

        try:
            count = self.chroma.delete_by_metadata(
                {"doc_hash": source_hash}
            )
            result.chunks_deleted = count
        except Exception as e:
            result.errors.append(f"ChromaDB delete failed: {e}")

        # 必须用 remove_by_doc_hash：旧代码调 remove_document(source_hash) 是按 chunk_id
        # 前缀匹配，而 chunk_id 前缀来自 sha256(source_path)[:8]，与文件内容 hash
        # 格式不同，会静默删不掉
        try:
            result.bm25_removed = bool(self.bm25.remove_by_doc_hash(
                source_hash, collection
            ))
        except Exception as e:
            result.errors.append(f"BM25 remove failed: {e}")

        try:
            images = self.images.list_images(doc_hash=source_hash)
            deleted_imgs = 0
            for img in images:
                if self.images.delete_image(img["image_id"]):
                    deleted_imgs += 1
            result.images_deleted = deleted_imgs
        except Exception as e:
            result.errors.append(f"ImageStorage delete failed: {e}")

        try:
            result.integrity_removed = self.integrity.remove_record(
                source_hash
            )
        except Exception as e:
            result.errors.append(f"FileIntegrity remove failed: {e}")

        if result.errors:
            result.success = False

        return result

    def get_collection_stats(
        self, collection: str | None = None
    ) -> CollectionStats:
        """统计 collection 的文档 / chunk / 图片数，collection 为 None 时统计全部。"""
        docs = self.list_documents(collection)
        chunk_total = sum(d.chunk_count for d in docs)
        image_total = sum(d.image_count for d in docs)

        return CollectionStats(
            collection=collection,
            document_count=len(docs),
            chunk_count=chunk_total,
            image_count=image_total,
        )

    def _count_chunks(self, source_hash: str) -> int:
        """统计 Chroma 中属于该文档的 chunk 数，异常时计为 0。"""
        try:
            results = self.chroma.collection.get(
                where={"doc_hash": source_hash}, include=[]
            )
            return len(results.get("ids", []))
        except Exception:
            return 0

    def _get_chunk_ids(self, source_hash: str) -> list[str]:
        """返回 Chroma 中属于该文档的 chunk ID。"""
        try:
            results = self.chroma.collection.get(
                where={"doc_hash": source_hash}, include=[]
            )
            return results.get("ids", [])
        except Exception:
            return []

    def _count_images(self, source_hash: str) -> int:
        """统计该文档的图片数。"""
        try:
            return len(self.images.list_images(doc_hash=source_hash))
        except Exception:
            return 0

    def _get_image_ids(self, source_hash: str) -> list[str]:
        """返回该文档的图片 ID。"""
        try:
            imgs = self.images.list_images(doc_hash=source_hash)
            return [img["image_id"] for img in imgs]
        except Exception:
            return []

    def _hash_from_path(self, source_path: str) -> str | None:
        """文件已不可读时，按路径从摄取历史中反查 source_hash。"""
        try:
            for rec in self.integrity.list_processed():
                if rec["file_path"] == source_path:
                    return rec["file_hash"]
        except Exception:
            pass
        return None
