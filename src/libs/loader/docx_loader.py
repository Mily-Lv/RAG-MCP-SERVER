"""基于 MarkItDown 的 DOCX 加载器。"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

try:
    from markitdown import MarkItDown

    MARKITDOWN_AVAILABLE = True
except ImportError:
    MARKITDOWN_AVAILABLE = False

from src.core.types import Document
from src.libs.loader.base_loader import BaseLoader
from src.libs.loader.loader_utils import compute_file_hash, extract_title

logger = logging.getLogger(__name__)


class DocxLoader(BaseLoader):
    """通过 MarkItDown 将 DOCX 归一化为 Markdown。"""

    def __init__(self):
        if not MARKITDOWN_AVAILABLE:
            raise ImportError(
                "MarkItDown is required for DocxLoader. "
                "Install with: pip install 'markitdown[docx]'"
            )
        self._markitdown = MarkItDown()

    def load(self, file_path: str | Path) -> Document:
        path = self._validate_file(file_path)
        if path.suffix.lower() != ".docx":
            raise ValueError(f"File is not a DOCX document: {path}")

        doc_hash = compute_file_hash(path)

        try:
            result = self._markitdown.convert(str(path))
            text_content = result.text_content if hasattr(result, "text_content") else str(result)
        except Exception as e:
            logger.error(f"Failed to parse DOCX {path}: {e}")
            raise RuntimeError(f"DOCX parsing failed: {e}") from e

        metadata: dict[str, Any] = {
            "source_path": str(path),
            "doc_type": "docx",
            "doc_hash": doc_hash,
        }
        title = extract_title(text_content)
        if title:
            metadata["title"] = title

        return Document(
            id=f"doc_{doc_hash[:16]}",
            text=text_content,
            metadata=metadata,
        )
