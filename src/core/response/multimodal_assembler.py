"""多模态组装：从 chunk metadata 里发现图片引用，读盘并 base64 编码为 MCP
ImageContent。图片按需加载，缺失或读失败只记日志，不影响文本响应。
"""

from __future__ import annotations

import base64
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mcp import types

from src.core.types import RetrievalResult

logger = logging.getLogger(__name__)


MIME_TYPE_MAP: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
    ".svg": "image/svg+xml",
}

# 文件头魔术字，在扩展名不可靠时兵底判型
MAGIC_BYTES: dict[bytes, str] = {
    b"\x89PNG\r\n\x1a\n": "image/png",
    b"\xff\xd8\xff": "image/jpeg",
    b"GIF87a": "image/gif",
    b"GIF89a": "image/gif",
    b"RIFF": "image/webp",  # WebP 以 RIFF 开头
    b"BM": "image/bmp",
}

# 文本中的图片占位符：[IMAGE: image_id]
IMAGE_PLACEHOLDER_PATTERN = re.compile(r"\[IMAGE:\s*([^\]]+)\]")


@dataclass
class ImageReference:
    """chunk 中的一个图片引用。

    text_offset / text_length 指向占位符在 chunk 文本中的位置；caption 由
    ImageCaptioner 写入 metadata.image_captions 后回填。
    """
    image_id: str
    file_path: str | None = None
    page: int | None = None
    text_offset: int | None = None
    text_length: int | None = None
    caption: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_id": self.image_id,
            "file_path": self.file_path,
            "page": self.page,
            "text_offset": self.text_offset,
            "text_length": self.text_length,
            "caption": self.caption,
        }


@dataclass
class ImageContent:
    """已读取并 base64 编码好的图片，待转为 MCP 响应块。"""
    image_id: str
    data: str  # base64 encoded
    mime_type: str
    caption: str | None = None

    def to_mcp_content(self) -> types.ImageContent:
        """转为 MCP ImageContent（注意协议字段名是 mimeType）。"""
        return types.ImageContent(
            type="image",
            data=self.data,
            mimeType=self.mime_type,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_id": self.image_id,
            "data": self.data,
            "mime_type": self.mime_type,
            "caption": self.caption,
        }


class MultimodalAssembler:
    """从检索结果抽取图片引用、读盘并组装为 MCP 内容块。"""

    def __init__(
        self,
        image_storage: Any | None = None,
        max_images_per_result: int = 5,
        include_captions: bool = True,
    ) -> None:
        """image_storage 为 None 时直接用 metadata 里的路径，不查图片索引库。"""
        self._image_storage = image_storage
        self.max_images_per_result = max_images_per_result
        self.include_captions = include_captions

    def extract_image_refs(
        self,
        result: RetrievalResult,
    ) -> list[ImageReference]:
        """抽取图片引用：优先用 metadata.images，没有则回退到解析文本里的 [IMAGE: id]。"""
        refs: list[ImageReference] = []
        metadata = result.metadata or {}

        images_list = metadata.get("images", [])
        if isinstance(images_list, list):
            for img_info in images_list[:self.max_images_per_result]:
                if isinstance(img_info, dict) and "id" in img_info:
                    ref = ImageReference(
                        image_id=img_info["id"],
                        file_path=img_info.get("path"),
                        page=img_info.get("page"),
                        text_offset=img_info.get("text_offset"),
                        text_length=img_info.get("text_length"),
                    )
                    refs.append(ref)

        # caption 统一从 metadata.image_captions 回填，键为 image_id。
        captions = metadata.get("image_captions", {})
        if isinstance(captions, dict):
            for ref in refs:
                if ref.image_id in captions:
                    ref.caption = captions[ref.image_id]

        if not refs and result.text:
            placeholders = IMAGE_PLACEHOLDER_PATTERN.findall(result.text)
            for image_id in placeholders[:self.max_images_per_result]:
                image_id = image_id.strip()
                ref = ImageReference(
                    image_id=image_id,
                    caption=captions.get(image_id) if isinstance(captions, dict) else None,
                )
                refs.append(ref)

        return refs

    def resolve_image_path(
        self,
        ref: ImageReference,
        collection: str | None = None,
    ) -> str | None:
        """解析图片的实际路径；三级回退，全部失败返回 None。"""
        # 1. metadata 里的显式路径
        if ref.file_path:
            path = Path(ref.file_path)
            if path.exists():
                return str(path.resolve())

        # 2. 图片索引库查询（外部依赖，异常不往上抛）
        if self._image_storage is not None:
            try:
                path = self._image_storage.get_image_path(ref.image_id)
                if path and Path(path).exists():
                    return path
            except Exception as e:
                logger.warning(f"ImageStorage lookup failed for {ref.image_id}: {e}")

        # 3. 约定路径 data/images/{collection}/{image_id}.{ext}
        if collection:
            from src.core.settings import resolve_path
            for ext in [".png", ".jpg", ".jpeg", ".webp"]:
                candidate = resolve_path(f"data/images/{collection}/{ref.image_id}{ext}")
                if candidate.exists():
                    return str(candidate.resolve())

        return None

    def load_image(
        self,
        file_path: str,
    ) -> ImageContent | None:
        """读取图片并 base64 编码；不存在、为空或读失败均返回 None。"""
        try:
            path = Path(file_path)
            if not path.exists():
                logger.warning(f"Image file not found: {file_path}")
                return None

            data = path.read_bytes()
            if not data:
                logger.warning(f"Empty image file: {file_path}")
                return None

            mime_type = self._detect_mime_type(path, data)

            base64_data = base64.b64encode(data).decode("utf-8")

            return ImageContent(
                image_id=path.stem,
                data=base64_data,
                mime_type=mime_type,
            )

        except Exception as e:
            logger.error(f"Failed to load image {file_path}: {e}")
            return None

    def _detect_mime_type(
        self,
        path: Path,
        data: bytes,
    ) -> str:
        """先看扩展名，再看魔术字，都认不出则当作 image/png。"""
        suffix = path.suffix.lower()
        if suffix in MIME_TYPE_MAP:
            return MIME_TYPE_MAP[suffix]

        for magic, mime_type in MAGIC_BYTES.items():
            if data.startswith(magic):
                return mime_type

        logger.debug(f"Unknown image format for {path}, defaulting to image/png")
        return "image/png"

    def assemble_for_result(
        self,
        result: RetrievalResult,
        collection: str | None = None,
    ) -> list[types.TextContent | types.ImageContent]:
        """为单条结果组装内容块；路径解不出或读不到的图片静默跳过。"""
        blocks: list[types.TextContent | types.ImageContent] = []

        refs = self.extract_image_refs(result)

        for ref in refs:
            file_path = self.resolve_image_path(ref, collection)
            if not file_path:
                logger.debug(f"Could not resolve path for image: {ref.image_id}")
                continue

            image_content = self.load_image(file_path)
            if image_content is None:
                continue

            # load_image 只能从文件名推 id，这里用引用里的真实 id 与 caption 覆盖。
            image_content.image_id = ref.image_id
            image_content.caption = ref.caption

            blocks.append(image_content.to_mcp_content())

            if self.include_captions and ref.caption:
                caption_text = f"**Image Caption ({ref.image_id}):** {ref.caption}"
                blocks.append(types.TextContent(type="text", text=caption_text))

        return blocks

    def assemble(
        self,
        results: list[RetrievalResult],
        collection: str | None = None,
    ) -> list[types.TextContent | types.ImageContent]:
        """组装多条结果的内容块，跳过跳结果重复出现的同一张图。"""
        all_blocks: list[types.TextContent | types.ImageContent] = []
        seen_image_ids: set = set()

        for result in results:
            blocks = self.assemble_for_result(result, collection)

            for block in blocks:
                if isinstance(block, types.ImageContent):
                    # MCP ImageContent 不带 image_id，只能拿 base64 前缀哈希去重。
                    data_hash = hash(block.data[:100])
                    if data_hash in seen_image_ids:
                        continue
                    seen_image_ids.add(data_hash)

                all_blocks.append(block)

        return all_blocks

    def has_images(self, result: RetrievalResult) -> bool:
        """结果是否带图片引用。"""
        refs = self.extract_image_refs(result)
        return len(refs) > 0

    def count_images(self, results: list[RetrievalResult]) -> int:
        """统计所有结果的图片引用总数（不去重）。"""
        total = 0
        for result in results:
            refs = self.extract_image_refs(result)
            total += len(refs)
        return total
