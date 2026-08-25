"""纯文本加载器。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.core.types import Document
from src.libs.loader.base_loader import BaseLoader
from src.libs.loader.loader_utils import compute_file_hash, extract_title


class TextLoader(BaseLoader):
    """将 ``.txt`` 文件加载为统一的 Document 结构。"""

    def __init__(self, encoding: str = "utf-8"):
        self.encoding = encoding

    def load(self, file_path: str | Path) -> Document:
        path = self._validate_file(file_path)
        if path.suffix.lower() != ".txt":
            raise ValueError(f"File is not a TXT document: {path}")

        try:
            text_content = path.read_text(encoding=self.encoding)
        except UnicodeDecodeError:
            text_content = path.read_text(encoding="utf-8-sig")
        except Exception as e:
            raise RuntimeError(f"TXT parsing failed: {e}") from e

        doc_hash = compute_file_hash(path)
        metadata: dict[str, Any] = {
            "source_path": str(path),
            "doc_type": "txt",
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
