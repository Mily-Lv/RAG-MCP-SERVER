"""全流程共用的核心数据类型：Document → Chunk → ChunkRecord，以及查询侧的
ProcessedQuery / RetrievalResult。所有类型都可与 dict/JSON 互转。
"""

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Document:
    """Loader 输出的整篇文档，尚未切分。

    text 为标准化 Markdown，图片以 `[IMAGE: {image_id}]` 占位符内嵌。
    metadata 必须包含 source_path；可选 doc_type / title / page_count / images。

    metadata.images 每项结构：
        id            图片标识，格式 {doc_hash}_{page}_{seq}
        path          存储路径，约定 data/images/{collection}/{image_id}.png
        page          原文页码，仅分页格式（PDF）有
        text_offset   占位符在 text 中的起始位置，0-based
        text_length   占位符长度，通常为 len("[IMAGE: {image_id}]")
        position      原文物理位置（PDF 坐标等），可选
    offset 与 length 一起用于精确定位，因此同一张图重复出现也能各自定位。
    """

    id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if "source_path" not in self.metadata:
            raise ValueError("Document metadata must contain 'source_path'")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Document":
        return cls(**data)


@dataclass
class Chunk:
    """切分后的文本块，Transform 流水线的输入。

    metadata 必须包含 source_path，并继承文档级元数据；chunk_index 为 0-based。
    start_offset / end_offset / source_ref 指回原文与父 Document.id，均可缺省。
    若块内含图片占位符，metadata.images 只应保留落在本块文本范围内的图片引用。
    """

    id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    start_offset: int | None = None
    end_offset: int | None = None
    source_ref: str | None = None

    def __post_init__(self):
        if "source_path" not in self.metadata:
            raise ValueError("Chunk metadata must contain 'source_path'")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Chunk":
        return cls(**data)


@dataclass
class ChunkRecord:
    """带向量的最终块，写入 vector store 的形态。

    id 必须稳定，upsert 依赖它保证幂等。metadata 除继承 Chunk 外还带 Transform
    的增强字段（title / summary / tags），以及 ImageCaptioner 写入的
    image_captions —— image_id 到描述文本的映射。sparse_vector 供 BM25 使用，可缺省。
    """

    id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    dense_vector: list[float] | None = None
    sparse_vector: dict[str, float] | None = None

    def __post_init__(self):
        if "source_path" not in self.metadata:
            raise ValueError("ChunkRecord metadata must contain 'source_path'")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ChunkRecord":
        return cls(**data)

    @classmethod
    def from_chunk(cls, chunk: Chunk, dense_vector: list[float] | None = None,
                   sparse_vector: dict[str, float] | None = None) -> "ChunkRecord":
        """由 Chunk 加向量构造，metadata 取副本避免与原 chunk 共享引用。"""
        return cls(
            id=chunk.id,
            text=chunk.text,
            metadata=chunk.metadata.copy(),
            dense_vector=dense_vector,
            sparse_vector=sparse_vector
        )


Metadata = dict[str, Any]
Vector = list[float]
SparseVector = dict[str, float]


@dataclass
class ProcessedQuery:
    """QueryProcessor 的输出：去停用词后的 keywords 与解析出的 filters。

    expanded_terms 为同义词扩展预留，当前链路不消费。
    """

    original_query: str
    keywords: list[str] = field(default_factory=list)
    filters: dict[str, Any] = field(default_factory=dict)
    expanded_terms: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ProcessedQuery":
        return cls(**data)


@dataclass
class RetrievalResult:
    """dense / sparse / hybrid 三条检索路径统一的结果类型。

    score 越大越相关，归一化到 [0, 1]。
    """

    chunk_id: str
    score: float
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not self.chunk_id:
            raise ValueError("chunk_id cannot be empty")
        if not isinstance(self.score, (int, float)):
            raise ValueError(f"score must be numeric, got {type(self.score).__name__}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RetrievalResult":
        return cls(**data)
