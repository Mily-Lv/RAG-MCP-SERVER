"""文档加载器：PDF / TXT / Markdown / DOCX 解析、工厂选择、文件指纹与公文元数据提取。"""

from src.libs.loader.base_loader import BaseLoader
from src.libs.loader.docx_loader import DocxLoader
from src.libs.loader.file_integrity import FileIntegrityChecker, SQLiteIntegrityChecker
from src.libs.loader.gov_doc_metadata import extract_gov_doc_metadata
from src.libs.loader.loader_factory import SUPPORTED_EXTENSIONS, LoaderFactory
from src.libs.loader.markdown_loader import MarkdownLoader
from src.libs.loader.pdf_loader import PdfLoader
from src.libs.loader.text_loader import TextLoader

__all__ = [
    "BaseLoader",
    "DocxLoader",
    "PdfLoader",
    "MarkdownLoader",
    "LoaderFactory",
    "SUPPORTED_EXTENSIONS",
    "TextLoader",
    "FileIntegrityChecker",
    "SQLiteIntegrityChecker",
    "extract_gov_doc_metadata",
]
