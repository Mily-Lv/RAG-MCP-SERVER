"""BM25 稀疏链路的共享分词器。

索引端（``ingestion.embedding.SparseEncoder``）与查询端
（``core.query_engine.QueryProcessor``）必须用完全一致的分词逻辑，否则索引为
``machine-learning`` 的词项永远不会被切成 ``machine`` + ``learning`` 的查询命中，
而且召回变差是静默的。因此全局只保留这一份实现。

jieba 负责 CJK 分词，但会在分隔符处切开 ASCII 复合词
（``machine-learning`` → ``machine``、``-``、``learning``）；技术语料依赖这些
复合词作为单一词项，所以先把它们提取出来绕过 jieba。
"""

import re

import jieba

# 由连字符/下划线/点连接的 ASCII 复合词，如 "machine-learning"、"gpt-4"、"3.11"。
# 要求每个分隔符两侧都是字母数字，因此句末标点（"end."）不会被吞掉。
_COMPOUND_TERM_RE = re.compile(r"[A-Za-z0-9]+(?:[-_.][A-Za-z0-9]+)+")

# 纯标点/空白构成的词项不携带 BM25 信号。
_PUNCTUATION_ONLY_RE = re.compile(r"[\s\W]+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """将 text 切分为 BM25 词项；ASCII 复合词保留为单一词项，其余交 jieba。

    纯标点词项被丢弃；大小写保持不变，由调用方决定是否转小写。
    """
    if not text:
        return []

    tokens: list[str] = []
    cursor = 0

    # 逐个取出复合词，只对它们之间的空隙调 jieba。
    for match in _COMPOUND_TERM_RE.finditer(text):
        tokens.extend(_segment(text[cursor:match.start()]))
        tokens.append(match.group())
        cursor = match.end()

    tokens.extend(_segment(text[cursor:]))

    return tokens


def _segment(fragment: str) -> list[str]:
    """对 fragment 调 jieba 分词并丢弃纯标点词项。"""
    if not fragment or not fragment.strip():
        return []

    segmented: list[str] = []
    for token in jieba.lcut(fragment):
        token = token.strip()
        if not token:
            continue
        if _PUNCTUATION_ONLY_RE.fullmatch(token):
            continue
        segmented.append(token)
    return segmented
