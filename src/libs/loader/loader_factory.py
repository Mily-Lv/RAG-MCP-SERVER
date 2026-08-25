"""根据文件扩展名选择文档加载器的工厂。"""

from __future__ import annotations

from pathlib import Path

from src.libs.loader.base_loader import BaseLoader
from src.libs.loader.docx_loader import DocxLoader
from src.libs.loader.markdown_loader import MarkdownLoader
from src.libs.loader.pdf_loader import PdfLoader
from src.libs.loader.text_loader import TextLoader

SUPPORTED_EXTENSIONS = (".pdf", ".txt", ".md", ".markdown", ".docx")


class LoaderFactory:
    """为支持的文档格式创建加载器实例。"""

    @staticmethod
    def create(
        file_path: str | Path,
        *,
        extract_images: bool = True,
        image_storage_dir: str | Path = "data/images",
    ) -> BaseLoader:
        suffix = Path(file_path).suffix.lower()

        if suffix == ".pdf":
            return PdfLoader(
                extract_images=extract_images,
                image_storage_dir=image_storage_dir,
            )
        if suffix == ".txt":
            return TextLoader()
        if suffix in MarkdownLoader.SUPPORTED_EXTENSIONS:
            return MarkdownLoader()
        if suffix == ".docx":
            return DocxLoader()

        raise ValueError(
            f"Unsupported file type: {suffix}. "
            f"Supported: {', '.join(SUPPORTED_EXTENSIONS)}"
        )
