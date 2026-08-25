"""分块适配层：将 Document 转为带元数据与可追溯信息的 Chunk。"""

from src.ingestion.chunking.document_chunker import DocumentChunker

__all__ = ["DocumentChunker"]
