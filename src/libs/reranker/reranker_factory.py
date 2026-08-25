"""Reranker 工厂：按 settings.rerank 配置创建对应实现。"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.libs.reranker.base_reranker import BaseReranker, NoneReranker

if TYPE_CHECKING:
    from src.core.settings import Settings


def _lazy_import_llm_reranker():
    """延迟导入，避免循环依赖。"""
    from src.libs.reranker.llm_reranker import LLMReranker
    return LLMReranker


def _lazy_import_cross_encoder_reranker():
    """延迟导入，避免循环依赖。"""
    from src.libs.reranker.cross_encoder_reranker import CrossEncoderReranker
    return CrossEncoderReranker


class RerankerFactory:
    """按配置创建 Reranker 实例；enabled=false 或 provider='none' 时返回 NoneReranker。"""

    _PROVIDERS: dict[str, type[BaseReranker]] = {}

    @classmethod
    def register_provider(cls, name: str, provider_class: type[BaseReranker]) -> None:
        """注册一个 Reranker provider 实现。"""
        if not issubclass(provider_class, BaseReranker):
            raise ValueError(
                f"Provider class {provider_class.__name__} must inherit from BaseReranker"
            )
        cls._PROVIDERS[name.lower()] = provider_class

    @classmethod
    def create(cls, settings: Settings, **override_kwargs: Any) -> BaseReranker:
        """按 settings.rerank 创建实例，override_kwargs 覆盖配置值。"""
        # 首次调用时才导入具体实现：cross_encoder 依赖 sentence-transformers，
        # 未安装时也不应影响 llm provider 的可用性。
        if "llm" not in cls._PROVIDERS:
            # Holds a class object, so the class-style name is intentional.
            LLMReranker = _lazy_import_llm_reranker()  # noqa: N806
            cls.register_provider("llm", LLMReranker)

        if "cross_encoder" not in cls._PROVIDERS:
            CrossEncoderReranker = _lazy_import_cross_encoder_reranker()  # noqa: N806
            cls.register_provider("cross_encoder", CrossEncoderReranker)

        try:
            rerank_settings = settings.rerank
            if rerank_settings is None:
                raise AttributeError("settings.rerank is None")
            provider_name = rerank_settings.provider.lower()
            enabled = bool(rerank_settings.enabled)
        except AttributeError as e:
            raise ValueError(
                "Missing required configuration: settings.rerank.provider. "
                "Please ensure 'rerank.provider' is specified in settings.yaml"
            ) from e

        if not enabled or provider_name == "none":
            return NoneReranker(settings=settings, **override_kwargs)

        provider_class = cls._PROVIDERS.get(provider_name)
        if provider_class is None:
            available = ", ".join(sorted(cls._PROVIDERS.keys())) if cls._PROVIDERS else "none"
            raise ValueError(
                f"Unsupported Reranker provider: '{provider_name}'. "
                f"Available providers: {available}."
            )

        try:
            return provider_class(settings=settings, **override_kwargs)
        except Exception as e:
            raise RuntimeError(
                f"Failed to instantiate Reranker provider '{provider_name}': {e}"
            ) from e

    @classmethod
    def list_providers(cls) -> list[str]:
        """返回已注册的 provider 名称（排序）。"""
        return sorted(cls._PROVIDERS.keys())
