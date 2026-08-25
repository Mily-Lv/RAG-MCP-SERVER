"""Markdown 加载器。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.core.types import Document
from src.libs.loader.base_loader import BaseLoader
from src.libs.loader.loader_utils import compute_file_hash, extract_title


class MarkdownLoader(BaseLoader):
    """加载 Markdown 文件并保留原有 Markdown 结构。"""

    SUPPORTED_EXTENSIONS = {".md", ".markdown"}

    def __init__(self, encoding: str = "utf-8"):
        self.encoding = encoding

    def load(self, file_path: str | Path) -> Document:
        path = self._validate_file(file_path)
        if path.suffix.lower() not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(f"File is not a Markdown document: {path}")

        try:
            text_content = path.read_text(encoding=self.encoding)
        except UnicodeDecodeError:
            text_content = path.read_text(encoding="utf-8-sig")
        except Exception as e:
            raise RuntimeError(f"Markdown parsing failed: {e}") from e

        doc_hash = compute_file_hash(path)
        metadata: dict[str, Any] = {
            "source_path": str(path),
            "doc_type": "md",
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
