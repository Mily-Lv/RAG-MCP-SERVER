"""文档加载器共用的辅助函数。"""

from __future__ import annotations

import hashlib
from pathlib import Path


def compute_file_hash(file_path: Path) -> str:
    """分块计算文件内容的 SHA256，避免大文件一次载入内存。"""
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def extract_title(text: str) -> str | None:
    """取首个 Markdown 标题作为标题，没有则退回首个非空行。"""
    lines = text.split("\n")

    for line in lines[:20]:
        line = line.strip()
        if line.startswith("# "):
            return line[2:].strip()

    for line in lines[:10]:
        line = line.strip()
        if line:
            return line

    return None
