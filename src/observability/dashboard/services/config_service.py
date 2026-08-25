"""Dashboard 配置读取服务：将 Settings 包装为总览页的组件卡片。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.core.settings import Settings, load_settings


@dataclass
class ComponentInfo:
    """单个组件的配置摘要。

    key 是稳定的机器标识，查找请用它；name 是展示文案，可能随时改写或本地化。
    """

    key: str
    name: str
    provider: str
    model: str
    extra: dict[str, Any]


class ConfigService:
    """只读式配置服务，settings 首次访问时惰汉加载。"""

    def __init__(self, settings_path: str | None = None) -> None:
        self._settings_path = settings_path
        self._settings: Settings | None = None


    def _load(self) -> Settings:
        if self._settings is None:
            self._settings = load_settings(self._settings_path)
        return self._settings

    def reload(self) -> None:
        """丢弃缓存，下次访问时重新从磁盘加载。"""
        self._settings = None

    @property
    def settings(self) -> Settings:
        return self._load()


    def get_component_cards(self) -> list[ComponentInfo]:
        """返回总览页需要的组件卡片列表。"""
        s = self._load()
        cards: list[ComponentInfo] = []

        cards.append(ComponentInfo(
            key="llm",
            name="大语言模型",
            provider=s.llm.provider,
            model=s.llm.model,
            extra={"temperature": s.llm.temperature, "max_tokens": s.llm.max_tokens},
        ))

        cards.append(ComponentInfo(
            key="embedding",
            name="向量化模型",
            provider=s.embedding.provider,
            model=s.embedding.model,
            extra={"dimensions": s.embedding.dimensions},
        ))

        cards.append(ComponentInfo(
            key="vector_store",
            name="向量数据库",
            provider=s.vector_store.provider,
            model=s.vector_store.collection_name,
            extra={"persist_directory": s.vector_store.persist_directory},
        ))

        cards.append(ComponentInfo(
            key="retrieval",
            name="检索引擎",
            provider="混合检索",
            model="稠密 + 稀疏 + RRF",
            extra={
                "dense_top_k": s.retrieval.dense_top_k,
                "sparse_top_k": s.retrieval.sparse_top_k,
                "fusion_top_k": s.retrieval.fusion_top_k,
            },
        ))

        cards.append(ComponentInfo(
            key="reranker",
            name="重排序器",
            provider=s.rerank.provider if s.rerank.enabled else "未启用",
            model=s.rerank.model if s.rerank.enabled else "-",
            extra={"enabled": s.rerank.enabled, "top_k": s.rerank.top_k},
        ))

        if s.vision_llm and s.vision_llm.enabled:
            cards.append(ComponentInfo(
                key="vision_llm",
                name="视觉大模型",
                provider=s.vision_llm.provider,
                model=s.vision_llm.model,
                extra={"max_image_size": s.vision_llm.max_image_size},
            ))

        if s.ingestion:
            cards.append(ComponentInfo(
                key="ingestion",
                name="数据摄取",
                provider=s.ingestion.splitter,
                model="-",
                extra={
                    "chunk_size": s.ingestion.chunk_size,
                    "chunk_overlap": s.ingestion.chunk_overlap,
                    "batch_size": s.ingestion.batch_size,
                },
            ))

        return cards
