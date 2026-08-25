"""分块适配层：把 libs.splitter 的纯文本切分结果转为带元数据的 Chunk。"""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

from src.core.types import Chunk, Document
from src.libs.splitter.splitter_factory import SplitterFactory

if TYPE_CHECKING:
    from src.core.settings import Settings


class DocumentChunker:
    """将 Document 切分为 Chunk，并补齐 ID、继承元数据与父文档引用。

    相对纯 splitter 的增量是：确定性 chunk ID、元数据继承、chunk_index 顺序位置、
    source_ref 父子追溯。
    """

    def __init__(self, settings: Settings):
        """按配置创建底层 splitter。"""
        self._settings = settings
        self._splitter = SplitterFactory.create(settings)

    def split_document(self, document: Document) -> list[Chunk]:
        """切分文档并返回带完整元数据的 Chunk 列表。"""
        if not document.text or not document.text.strip():
            raise ValueError(f"Document {document.id} has no text content to split")

        text_fragments = self._splitter.split_text(document.text)

        if not text_fragments:
            raise ValueError(
                f"Splitter returned no chunks for document {document.id}. "
                f"Text length: {len(document.text)}"
            )

        chunks: list[Chunk] = []
        for index, text in enumerate(text_fragments):
            chunk_id = self._generate_chunk_id(document.id, index, text)
            chunk_metadata = self._inherit_metadata(document, index, text)

            chunk = Chunk(
                id=chunk_id,
                text=text,
                metadata=chunk_metadata
            )
            chunks.append(chunk)

        return chunks

    def _generate_chunk_id(self, doc_id: str, index: int, text: str) -> str:
        """生成确定性 chunk ID：{doc_id}_{index:04d}_{正文 SHA256 前 8 位}。

        同一输入始终得到同一 ID，重复切分不会产生新 ID。
        """
        content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]

        return f"{doc_id}_{index:04d}_{content_hash}"

    def _inherit_metadata(self, document: Document, chunk_index: int, chunk_text: str = "") -> dict:
        """继承文档元数据并补充 chunk_index、source_ref、image_refs 等字段。"""
        import re

        # 浅拷贝即可（值均为基础类型）；公文字段 issuer / doc_number 等一并传递到
        # 每个 chunk，检索结果才能直接展示出处
        chunk_metadata = document.metadata.copy()

        doc_images = document.metadata.get("images", [])

        # 文档级 images 覆盖全篇，对单个 chunk 是噪声，改为按占位符回填本 chunk 的图片
        chunk_metadata.pop("images", None)

        chunk_metadata["chunk_index"] = chunk_index
        chunk_metadata["source_ref"] = document.id

        image_refs = []
        if chunk_text:
            pattern = r'\[IMAGE:\s*([^\]]+)\]'
            matches = re.findall(pattern, chunk_text)
            image_refs = [m.strip() for m in matches]

        chunk_metadata["image_refs"] = image_refs

        # ImageCaptioner 需要图片路径调 Vision API，因此这里带上完整图片元数据
        chunk_images = []
        if image_refs and doc_images:
            image_lookup = {img.get("id"): img for img in doc_images}
            for img_id in image_refs:
                if img_id in image_lookup:
                    chunk_images.append(image_lookup[img_id])

        if chunk_images:
            chunk_metadata["images"] = chunk_images

        if chunk_images:
            chunk_metadata["page_num"] = chunk_images[0].get("page")

        return chunk_metadata
