"""PDF 加载器：MarkItDown 转 Markdown，PyMuPDF 抽取内嵌图片并在原位置插入占位符。"""

from __future__ import annotations

import hashlib
import io
import logging
from pathlib import Path
from typing import Any

from PIL import Image

from src.core.types import Document
from src.libs.loader.base_loader import BaseLoader
from src.libs.loader.gov_doc_metadata import extract_gov_doc_metadata

# 屏蔽 pdfminer 字体警告（如 "Could not get FontBBox ..."）。
# pdfminer 是间接依赖：MarkItDown → pdfplumber → pdfminer.six
logging.getLogger("pdfminer").setLevel(logging.ERROR)

try:
    from markitdown import MarkItDown
    MARKITDOWN_AVAILABLE = True
except ImportError:
    MARKITDOWN_AVAILABLE = False

try:
    import fitz  # PyMuPDF
    PYMUPDF_AVAILABLE = True
except ImportError:
    PYMUPDF_AVAILABLE = False

logger = logging.getLogger(__name__)


class PdfLoader(BaseLoader):
    """PDF 加载器：文本转 Markdown，图片存入 data/images/{doc_hash}/ 并在正文中插入
    ``[IMAGE: {image_id}]`` 占位符，图片元数据记入 Document.metadata.images。

    图片抽取失败时只记警告并降级为纯文本解析；未安装 pymupdf 时会静默丢弃所有图片。
    """

    def __init__(
        self,
        extract_images: bool = True,
        image_storage_dir: str | Path = "data/images"
    ):
        if not MARKITDOWN_AVAILABLE:
            raise ImportError(
                "MarkItDown is required for PdfLoader. "
                "Install with: pip install markitdown"
            )

        self.extract_images = extract_images
        self.image_storage_dir = Path(image_storage_dir)
        self._markitdown = MarkItDown()

    def load(self, file_path: str | Path) -> Document:
        """解析 PDF，返回带 Markdown 文本与元数据的 Document。"""
        path = self._validate_file(file_path)
        if path.suffix.lower() != '.pdf':
            raise ValueError(f"File is not a PDF: {path}")

        # doc_hash 同时用作文档 ID 与图片存储目录名
        doc_hash = self._compute_file_hash(path)
        doc_id = f"doc_{doc_hash[:16]}"

        try:
            result = self._markitdown.convert(str(path))
            text_content = result.text_content if hasattr(result, 'text_content') else str(result)
        except Exception as e:
            logger.error(f"Failed to parse PDF {path}: {e}")
            raise RuntimeError(f"PDF parsing failed: {e}") from e

        metadata: dict[str, Any] = {
            "source_path": str(path),
            "doc_type": "pdf",
            "doc_hash": doc_hash,
        }

        title = self._extract_title(text_content)
        if title:
            metadata["title"] = title

        try:
            gov_metadata = extract_gov_doc_metadata(text_content)
            for key, value in gov_metadata.items():
                if value:  # 跳过空字符串，但保留 "长期有效"
                    metadata[key] = value
            found_gov_fields = [k for k, v in gov_metadata.items() if v]
            if found_gov_fields:
                logger.info(f"  Extracted gov-doc metadata: {found_gov_fields}")
        except Exception as e:
            # 公文元数据提取失败不得阻止文档加载
            logger.warning(f"Gov-doc metadata extraction failed for {path}: {e}")

        if self.extract_images:
            try:
                text_content, images_metadata = self._extract_and_process_images(
                    path, text_content, doc_hash
                )
                if images_metadata:
                    metadata["images"] = images_metadata
            except Exception as e:
                # 图片抽取属可选能力，失败时降级为纯文本
                logger.warning(
                    f"Image extraction failed for {path}, continuing with text-only: {e}"
                )

        return Document(
            id=doc_id,
            text=text_content,
            metadata=metadata
        )

    def _compute_file_hash(self, file_path: Path) -> str:
        """分块计算文件 SHA256。"""
        sha256 = hashlib.sha256()
        with open(file_path, 'rb') as f:
            for chunk in iter(lambda: f.read(8192), b''):
                sha256.update(chunk)
        return sha256.hexdigest()

    def _extract_title(self, text: str) -> str | None:
        """取首个 Markdown 标题作为标题，没有则退回首个非空行。"""
        lines = text.split('\n')

        for line in lines[:20]:
            line = line.strip()
            if line.startswith('# '):
                return line[2:].strip()

        for line in lines[:10]:
            line = line.strip()
            if line and len(line) > 0:
                return line

        return None

    def _extract_and_process_images(
        self,
        pdf_path: Path,
        text_content: str,
        doc_hash: str
    ) -> tuple[str, list[dict[str, Any]]]:
        """抽取 PDF 内嵌图片，并在图片原位置插入占位符，返回 (改写后的文本, 图片元数据)。

        占位符定位思路：``page.get_text("dict")`` 返回的 block 按 Y 坐标（即阅读顺序）
        排列，因此取图片 block 之前最近的文本作为锚点，在 MarkItDown 输出中定位该锚点
        并紧跟其后插入占位符。这样切 chunk 后，图片引用会落在正确的 chunk 上。
        """
        if not self.extract_images:
            logger.debug(f"Image extraction disabled for {pdf_path}")
            return text_content, []

        if not PYMUPDF_AVAILABLE:
            logger.warning(f"PyMuPDF not available, skipping image extraction for {pdf_path}")
            return text_content, []

        images_metadata = []

        try:
            image_dir = self.image_storage_dir / doc_hash
            image_dir.mkdir(parents=True, exist_ok=True)

            doc = fitz.open(pdf_path)

            # 记录已处理的 xref，避免同一张图被重复抽取
            seen_xrefs: set = set()

            # (锚点文本, 占位符) 对；锚点取自阅读顺序上紧邻图片之前的 block
            insertions: list[tuple[str, str]] = []

            global_img_idx = 0  # 跨所有页面的全局计数

            for page_num in range(len(doc)):
                page = doc[page_num]

                # get_text("dict") 的 block 按 Y 坐标排序，文本(type 0)与图片(type 1)交错
                text_dict = page.get_text("dict", flags=fitz.TEXT_PRESERVE_IMAGES)
                blocks = text_dict.get("blocks", [])

                page_img_count = 0
                for block_idx, block in enumerate(blocks):
                    if block.get("type") != 1:
                        continue

                    xref = block.get("xref", -1)
                    if xref > 0 and xref in seen_xrefs:
                        continue
                    if xref > 0:
                        seen_xrefs.add(xref)

                    image_bytes = block.get("image")
                    if not image_bytes and xref > 0:
                        try:
                            base_image = doc.extract_image(xref)
                            image_bytes = base_image["image"]
                        except Exception:
                            continue

                    # block dict 未带图片字节时退回 XObject 抽取
                    if not image_bytes:
                        try:
                            img_list = page.get_images(full=True)
                            for img_info in img_list:
                                ixref = img_info[0]
                                if ixref not in seen_xrefs:
                                    seen_xrefs.add(ixref)
                                    base = doc.extract_image(ixref)
                                    ib = base["image"]
                                    if len(ib) >= 200:
                                        image_bytes = ib
                                        xref = ixref
                                        break
                        except Exception:
                            pass

                    if not image_bytes or len(image_bytes) < 200:
                        continue

                    image_ext = self._detect_image_format(image_bytes)
                    if xref > 0 and xref in seen_xrefs:
                        # 上面已通过 get_images 抽取过，沿用其声明的扩展名
                        try:
                            base_image = doc.extract_image(xref)
                            image_ext = base_image.get("ext", image_ext)
                        except Exception:
                            pass

                    img_index = global_img_idx + 1
                    global_img_idx += 1
                    page_img_count += 1

                    image_id = self._generate_image_id(doc_hash, page_num + 1, img_index)
                    image_filename = f"{image_id}.{image_ext}"
                    image_path = image_dir / image_filename

                    with open(image_path, "wb") as img_file:
                        img_file.write(image_bytes)

                    try:
                        img = Image.open(io.BytesIO(image_bytes))
                        width, height = img.size
                    except Exception:
                        width, height = 0, 0

                    try:
                        relative_path = image_path.relative_to(Path.cwd())
                    except ValueError:
                        relative_path = image_path.absolute()

                    image_metadata = {
                        "id": image_id,
                        "path": str(relative_path),
                        "page": page_num + 1,
                        "position": {
                            "width": width,
                            "height": height,
                            "page": page_num + 1,
                            "index": img_index,
                        },
                    }
                    images_metadata.append(image_metadata)

                    placeholder = f"[IMAGE: {image_id}]"

                    anchor = self._find_preceding_anchor(blocks, block_idx)

                    insertions.append((anchor, placeholder))

                    logger.debug(
                        f"Extracted image {image_id} from page {page_num + 1} "
                        f"(anchor: \"{anchor[:40]}\")"
                    )

                if page_img_count > 0:
                    logger.debug(
                        f"  Page {page_num + 1}: extracted {page_img_count} image(s)"
                    )

            # 退回路径：block 扫描一张图也没找到时，改为文档级全量 xref 扫描
            if not images_metadata:
                self._extract_images_document_scan(
                    doc, doc_hash, image_dir,
                    seen_xrefs, images_metadata,
                )

            doc.close()

            modified_text = self._insert_placeholders_by_anchors(
                text_content, insertions
            )

            if images_metadata:
                logger.info(f"Extracted {len(images_metadata)} images from {pdf_path}")
            else:
                # 一张图都没抽到时输出诊断信息，区分“本就无图”与“图为矢量绘制”
                doc_reopened = fitz.open(pdf_path)
                _total_img_xrefs = sum(
                    1 for x in range(1, doc_reopened.xref_length())
                    if doc_reopened.xref_is_image(x)
                )
                _total_pages = len(doc_reopened)
                _total_xobjs = sum(
                    1 for x in range(1, doc_reopened.xref_length())
                    if "/Subtype /Form" in doc_reopened.xref_object(x)
                )
                doc_reopened.close()
                logger.info(
                    f"No images found in {pdf_path} "
                    f"(pages={_total_pages}, image_xobjects={_total_img_xrefs}, "
                    f"form_xobjects={_total_xobjs}). "
                    f"If the PDF contains visual content (photos, charts), they may "
                    f"be rendered as vector graphics or CSS/SVG drawings which "
                    f"PyMuPDF cannot extract as bitmap images."
                )

            return modified_text, images_metadata

        except Exception as e:
            logger.warning(f"Image extraction failed for {pdf_path}: {e}")
            return text_content, []

    @staticmethod
    def _find_preceding_anchor(
        blocks: list, image_block_idx: int, max_len: int = 60
    ) -> str:
        """取图片 block 之前最近一个文本 block 的末行（最多 max_len 字）作为定位锚点。

        前面没有文本时返回空串，调用方会把占位符插到文本开头。
        """
        for idx in range(image_block_idx - 1, -1, -1):
            block = blocks[idx]
            if block.get("type") != 0:
                continue
            last_text = ""
            for line in block.get("lines", []):
                line_text = "".join(span.get("text", "") for span in line.get("spans", []))
                if line_text.strip():
                    last_text = line_text.strip()
            if last_text:
                return last_text[:max_len]
        return ""

    @staticmethod
    def _insert_placeholders_by_anchors(
        text_content: str,
        insertions: list[tuple[str, str]],
    ) -> str:
        """按锚点文本将图片占位符插入 Markdown 正文。

        每个 ``(anchor, placeholder)`` 对：在正文中找到 anchor 并紧跟其后插入占位符；
        anchor 为空（图在页首）则插到文本开头。插入按偏移量从后往前执行，
        以保证已计算出的偏移量不会被后续插入打乱。
        """
        if not insertions:
            return text_content

        import re as _re

        def _norm(s: str) -> str:
            """归并空白字符，用于模糊匹配。"""
            return _re.sub(r"\s+", " ", s).strip()

        norm_content = _norm(text_content)

        resolved: list[tuple[int, str]] = []  # (偏移量, 占位符)
        search_start = 0  # 单向游标 —— 锚点本身按阅读顺序出现

        for anchor, placeholder in insertions:
            if not anchor:
                resolved.append((0, f"\n{placeholder}\n"))
                continue

            anchor_norm = _norm(anchor)

            norm_idx = norm_content.find(anchor_norm, search_start)
            if norm_idx == -1:
                # 首页图片的锚点可能在游标之前，重头再找一次
                norm_idx = norm_content.find(anchor_norm)

            if norm_idx != -1:
                orig_idx = PdfLoader._norm_index_to_orig(text_content, norm_idx)
                orig_idx += len(anchor)  # 插到 anchor 之后
                resolved.append((orig_idx, f"\n{placeholder}\n"))
                search_start = norm_idx + len(anchor_norm)
            else:
                # 定位失败时退回到文本末尾，宁可位置不准也不丢弃图片引用
                logger.debug(
                    f"Could not locate anchor \"{anchor[:40]}\" in text, "
                    f"appending placeholder at end"
                )
                resolved.append((len(text_content), f"\n{placeholder}\n"))

        resolved.sort(key=lambda x: x[0], reverse=True)

        modified = text_content
        for offset, ph in resolved:
            modified = modified[:offset] + ph + modified[offset:]

        return modified

    def _extract_images_document_scan(
        self,
        doc: fitz.Document,
        doc_hash: str,
        image_dir: Path,
        seen_xrefs: set,
        images_metadata: list[dict[str, Any]],
    ) -> None:
        """退回路径：扫描文档全部 xref，抽取 block 扫描遗漏的 Image XObject。

        部分 PDF（尤其是浏览器“打印为 PDF”的输出）把图片嵌在 Form XObject 或
        可选内容组里，``page.get_images()`` 与 ``page.get_text("dict")`` 都发现不了。
        这里找到的图只存盘并记入 ``metadata["images"]`` 供下游注册，不插入正文占位符
        —— 因为拿不到它们的锚点位置。
        """
        all_image_xrefs: list[int] = []
        for xref in range(1, doc.xref_length()):
            if doc.xref_is_image(xref) and xref not in seen_xrefs:
                all_image_xrefs.append(xref)

        if not all_image_xrefs:
            return

        logger.info(
            f"Document-level scan found {len(all_image_xrefs)} image(s) "
            f"not discovered by block-level scan"
        )

        for img_xref in all_image_xrefs:
            try:
                seen_xrefs.add(img_xref)
                base_image = doc.extract_image(img_xref)
                image_bytes = base_image["image"]
                image_ext = base_image["ext"]

                if len(image_bytes) < 200:
                    continue

                image_id = self._generate_image_id(doc_hash, 0, img_xref)
                image_filename = f"{image_id}.{image_ext}"
                image_path = image_dir / image_filename

                with open(image_path, "wb") as img_file:
                    img_file.write(image_bytes)

                try:
                    img = Image.open(io.BytesIO(image_bytes))
                    width, height = img.size
                except Exception:
                    width, height = 0, 0

                try:
                    relative_path = image_path.relative_to(Path.cwd())
                except ValueError:
                    relative_path = image_path.absolute()

                image_metadata = {
                    "id": image_id,
                    "path": str(relative_path),
                    "page": 0,
                    "position": {
                        "width": width,
                        "height": height,
                        "page": 0,
                        "index": img_xref,
                    },
                }
                images_metadata.append(image_metadata)

                logger.info(
                    f"Document-level scan extracted image {image_id} "
                    f"(xref={img_xref})"
                )

            except Exception as e:
                logger.warning(
                    f"Failed to extract document-level image (xref={img_xref}): {e}"
                )

    @staticmethod
    def _detect_image_format(image_bytes: bytes) -> str:
        """根据 magic bytes 识别图片格式，无法判定时退回 ``"png"``。"""
        if image_bytes[:8] == b'\x89PNG\r\n\x1a\n':
            return "png"
        if image_bytes[:2] == b'\xff\xd8':
            return "jpeg"
        if image_bytes[:4] == b'RIFF' and image_bytes[8:12] == b'WEBP':
            return "webp"
        if image_bytes[:6] in (b'GIF87a', b'GIF89a'):
            return "gif"
        if image_bytes[:4] == b'\x00\x00\x01\x00' or image_bytes[:4] == b'\x00\x00\x02\x00':
            return "ico"
        if image_bytes[:2] == b'BM':
            return "bmp"
        if image_bytes[:4] == b'\x00\x00\x00' and image_bytes[4:8] == b'ftyp':
            return "heic"
        return "png"

    @staticmethod
    def _norm_index_to_orig(text: str, norm_idx: int) -> int:
        """将归一化文本中的下标近似映射回原文下标。

        ``_norm()`` 会把连续空白压成一个空格，因此位置会错位；此处同步扫描
        原串与归一化串来反推偏移量。
        """
        import re as _re

        orig = 0
        n_pos = 0
        while orig < len(text) and n_pos < norm_idx:
            m = _re.match(r"\s+", text[orig:])
            if m:
                orig += m.end()
                n_pos += 1
            else:
                orig += 1
                n_pos += 1
        return orig

    @staticmethod
    def _generate_image_id(doc_hash: str, page: int, sequence: int) -> str:
        """生成图片唯一 ID，形式为 ``{doc_hash 前8位}_{页码}_{序号}``。"""
        return f"{doc_hash[:8]}_{page}_{sequence}"
