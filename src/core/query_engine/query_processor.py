"""Query 预处理：提取 keywords、过滤中英文停用词、解析 ``key:value`` 过滤语法。"""

import re
from dataclasses import dataclass, field
from re import Pattern
from typing import Any

from src.core.tokenization import tokenize as tokenize_for_bm25
from src.core.types import ProcessedQuery

# 中文停用词
CHINESE_STOPWORDS: set[str] = {
    # 疑问词
    "如何", "怎么", "怎样", "什么", "哪个", "哪些", "为什么", "为何",
    "谁", "多少", "几", "是否", "能否", "可否",
    # 助词
    "的", "地", "得", "了", "着", "过", "吗", "呢", "吧", "啊", "呀",
    # 介词/连词
    "在", "于", "和", "与", "或", "及", "并", "而", "但", "但是",
    "因为", "所以", "如果", "那么", "虽然", "然而",
    # 代词
    "我", "你", "他", "她", "它", "我们", "你们", "他们", "这", "那",
    "这个", "那个", "这些", "那些", "这里", "那里",
    # 副词
    "很", "非常", "特别", "更", "最", "都", "也", "还", "又", "再",
    "已", "已经", "正在", "将", "会", "能", "可以", "应该", "必须",
    # 动词(通用)
    "是", "有", "做", "进行", "使用", "通过",
    # 量词
    "个", "种", "类",
    # 标点等
    "？", "。", "！", "，", "、",
}

# 英文停用词
ENGLISH_STOPWORDS: set[str] = {
    # Articles
    "a", "an", "the",
    # Prepositions
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "as",
    "into", "about", "through", "between", "after", "before",
    # Conjunctions
    "and", "or", "but", "if", "then", "because", "while", "although",
    # Pronouns
    "i", "you", "he", "she", "it", "we", "they", "this", "that",
    "these", "those", "what", "which", "who", "whom", "whose",
    # Auxiliary verbs
    "is", "am", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would",
    "could", "should", "may", "might", "must", "can",
    # Common verbs
    "get", "use", "make",
    # Question words
    "how", "why", "when", "where",
    # Others
    "not", "no", "yes", "so", "very", "just", "also", "too",
}

DEFAULT_STOPWORDS: set[str] = CHINESE_STOPWORDS | ENGLISH_STOPWORDS

# 过滤语法 key:value
FILTER_PATTERN: Pattern = re.compile(r'(\w+):([^\s]+)')


@dataclass
class QueryProcessorConfig:
    """QueryProcessor 的配置项。"""
    stopwords: set[str] = field(default_factory=lambda: DEFAULT_STOPWORDS.copy())
    min_keyword_length: int = 1
    max_keywords: int = 20
    enable_filter_parsing: bool = True


class QueryProcessor:
    """预处理用户 query：提取 keywords、过滤停用词、解析过滤语法。"""

    def __init__(self, config: QueryProcessorConfig | None = None):
        """config 为 None 时使用默认配置。"""
        self.config = config or QueryProcessorConfig()

    def process(self, query: str) -> ProcessedQuery:
        """把原始 query 处理为含 keywords 与 filters 的 ProcessedQuery。"""
        if not query or not query.strip():
            return ProcessedQuery(
                original_query=query or "",
                keywords=[],
                filters={}
            )

        normalized = self._normalize(query)
        filters, query_without_filters = self._extract_filters(normalized)
        tokens = self._tokenize(query_without_filters)
        keywords = self._filter_keywords(tokens)

        return ProcessedQuery(
            original_query=query,
            keywords=keywords,
            filters=filters
        )

    def _normalize(self, query: str) -> str:
        """规范化 query：去首尾空白并压缩连续空白。"""
        normalized = " ".join(query.split())
        return normalized

    def _extract_filters(self, query: str) -> tuple[dict[str, Any], str]:
        """解析 ``key:value`` 过滤语法，返回 (filters, 去掉过滤语法后的 query)。

        支持形如 ``collection:api-docs keyword1 keyword2`` 的写法。
        """
        if not self.config.enable_filter_parsing:
            return {}, query

        filters: dict[str, Any] = {}

        matches = FILTER_PATTERN.findall(query)
        for key, value in matches:
            key_lower = key.lower()
            if key_lower in ("collection", "col", "c"):
                filters["collection"] = value
            elif key_lower in ("type", "doc_type", "t"):
                filters["doc_type"] = value
            elif key_lower in ("source", "src", "s"):
                filters["source_path"] = value
            elif key_lower in ("tag", "tags"):
                # tags 支持逗号分隔的多值
                if "tags" not in filters:
                    filters["tags"] = []
                filters["tags"].extend(value.split(","))
            else:
                filters[key] = value

        query_without_filters = FILTER_PATTERN.sub("", query).strip()
        query_without_filters = " ".join(query_without_filters.split())

        return filters, query_without_filters

    def _tokenize(self, text: str) -> list[str]:
        """分词。

        复用共享的 BM25 分词器（``src.core.tokenization``），与索引端的
        SparseEncoder 完全一致——两端分词不一致会让 BM25 静默失配。
        中文由 jieba 切分，``machine-learning``、``gpt-4`` 之类的 ASCII
        复合词保留为单一词项。
        """
        return tokenize_for_bm25(text)

    def _filter_keywords(self, tokens: list[str]) -> list[str]:
        """去停用词、去重（不区分大小写）、限长限量，返回有序关键词。"""
        seen: set[str] = set()
        keywords: list[str] = []

        for token in tokens:
            token_lower = token.lower()

            if token_lower in seen:
                continue

            # 停用词表同时按原样与小写匹配
            if token in self.config.stopwords or token_lower in self.config.stopwords:
                continue

            if len(token) < self.config.min_keyword_length:
                continue

            # 保留原始大小写作为关键词
            seen.add(token_lower)
            keywords.append(token)

            if len(keywords) >= self.config.max_keywords:
                break

        return keywords

    def add_stopwords(self, words: set[str]) -> None:
        """向停用词集合添加词语。"""
        self.config.stopwords.update(words)

    def remove_stopwords(self, words: set[str]) -> None:
        """从停用词集合移除词语。"""
        self.config.stopwords -= words


def create_query_processor(
    stopwords: set[str] | None = None,
    min_keyword_length: int = 1,
    max_keywords: int = 20,
    enable_filter_parsing: bool = True
) -> QueryProcessor:
    """按给定参数创建 QueryProcessor；stopwords 为 None 时用默认停用词表。"""
    config = QueryProcessorConfig(
        stopwords=stopwords if stopwords is not None else DEFAULT_STOPWORDS.copy(),
        min_keyword_length=min_keyword_length,
        max_keywords=max_keywords,
        enable_filter_parsing=enable_filter_parsing
    )
    return QueryProcessor(config)
