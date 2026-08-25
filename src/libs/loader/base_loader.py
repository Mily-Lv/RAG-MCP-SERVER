"""文档加载器的抽象基类，将不同格式统一为 Document 结构。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from src.core.types import Document


class BaseLoader(ABC):
    """文档加载器基类。

    加载器只做格式解析与归一化（尽可能输出 Markdown），不负责 chunk 切分；
    图片抽取等可选能力失败时应降级为纯文本解析，不得中断加载。
    """

    @abstractmethod
    def load(self, file_path: str | Path) -> Document:
        """解析文档并返回 Document，metadata 至少包含 'source_path'。

        Raises:
            FileNotFoundError: 文件不存在。
            ValueError: 文件格式无效或不支持。
            RuntimeError: 解析致命失败。
        """
        pass

    @staticmethod
    def _validate_file(file_path: str | Path) -> Path:
        """校验路径存在且为文件，返回 resolve 后的 Path。"""
        path = Path(file_path).resolve()
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        if not path.is_file():
            raise ValueError(f"Path is not a file: {path}")
        return path
