"""Sparse 编码器：从 chunk 文本提取 BM25 词项统计。"""

from collections import Counter
from typing import Any

from src.core.tokenization import tokenize as tokenize_for_bm25
from src.core.types import Chunk


class SparseEncoder:
    """将 chunk 编码为 BM25 词项统计，索引构建由 BM25Indexer 负责。

    每个 chunk 输出 chunk_id / term_frequencies / doc_length / unique_terms。
    """

    def __init__(
        self,
        min_term_length: int = 2,
        lowercase: bool = True,
    ):
        """初始化编码器。"""
        if min_term_length < 1:
            raise ValueError(f"min_term_length must be >= 1, got {min_term_length}")

        self.min_term_length = min_term_length
        self.lowercase = lowercase

    def encode(
        self,
        chunks: list[Chunk],
        trace: Any | None = None,
    ) -> list[dict[str, Any]]:
        """逐个 chunk 统计词频、文档长度与唯一词数，顺序与输入一致。"""
        if not chunks:
            raise ValueError("Cannot encode empty chunks list")

        results = []

        for i, chunk in enumerate(chunks):
            if not chunk.text or not chunk.text.strip():
                raise ValueError(
                    f"Chunk at index {i} (id={chunk.id}) has empty or whitespace-only text"
                )

            terms = self._tokenize(chunk.text)
            term_frequencies = Counter(terms)

            stat_dict = {
                "chunk_id": chunk.id,
                "term_frequencies": dict(term_frequencies),
                "doc_length": len(terms),
                "unique_terms": len(term_frequencies),
            }

            results.append(stat_dict)

        return results

    def _tokenize(self, text: str) -> list[str]:
        """分词。

        必须使用共享分词器 src.core.tokenization，保证索引端与查询端
        (QueryProcessor) 切分完全一致，否则 BM25 无法命中；ASCII 复合词
        如 machine-learning、gpt-4 保留为单一词项。
        """
        tokens = tokenize_for_bm25(text)

        if self.lowercase:
            tokens = [t.lower() for t in tokens]

        terms = [t for t in tokens if len(t) >= self.min_term_length]

        return terms

    def get_corpus_stats(
        self,
        encoded_chunks: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """汇总语料级统计：文档数、平均文档长度、各词项的文档频率 (DF)。"""
        if not encoded_chunks:
            return {
                "num_docs": 0,
                "avg_doc_length": 0.0,
                "document_frequency": {}
            }

        num_docs = len(encoded_chunks)
        total_length = sum(chunk["doc_length"] for chunk in encoded_chunks)
        avg_doc_length = total_length / num_docs if num_docs > 0 else 0.0

        doc_freq: dict[str, int] = {}
        for chunk_stats in encoded_chunks:
            # DF 按“出现过的文档数”计，同一 chunk 内重复出现只记 1 次
            for term in chunk_stats["term_frequencies"].keys():
                doc_freq[term] = doc_freq.get(term, 0) + 1

        return {
            "num_docs": num_docs,
            "avg_doc_length": avg_doc_length,
            "document_frequency": doc_freq,
        }
