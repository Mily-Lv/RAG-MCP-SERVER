"""Splitter 工厂：按 settings.ingestion.splitter 配置创建对应实现。"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.libs.splitter.base_splitter import BaseSplitter

if TYPE_CHECKING:
    from src.core.settings import Settings


def _register_builtin_providers() -> None:
    """注册内置 splitter，模块导入时自动调用。"""
    # 就地导入以避免循环导入；缺少可选依赖时静默跳过该 provider。
    try:
        from src.libs.splitter.recursive_splitter import RecursiveSplitter
        SplitterFactory.register_provider("recursive", RecursiveSplitter)
    except ImportError:
        pass  # 未安装 langchain 依赖，RecursiveSplitter 不可用


class SplitterFactory:
    """按配置创建 Splitter 实例；provider 未知时快速失败。"""

    _PROVIDERS: dict[str, type[BaseSplitter]] = {}

    @classmethod
    def register_provider(cls, name: str, provider_class: type[BaseSplitter]) -> None:
        """注册一个 Splitter provider 实现。"""
        if not issubclass(provider_class, BaseSplitter):
            raise ValueError(
                f"Provider class {provider_class.__name__} must inherit from BaseSplitter"
            )
        cls._PROVIDERS[name.lower()] = provider_class

    @classmethod
    def create(cls, settings: Settings, **override_kwargs: Any) -> BaseSplitter:
        """按 settings.ingestion.splitter 创建实例，override_kwargs 覆盖配置值。"""
        try:
            ingestion_settings = settings.ingestion
            if ingestion_settings is None:
                raise AttributeError("settings.ingestion is None")
            provider_name = ingestion_settings.splitter.lower()
        except AttributeError as e:
            raise ValueError(
                "Missing required configuration: settings.ingestion.splitter. "
                "Please ensure 'ingestion.splitter' is specified in settings.yaml"
            ) from e

        provider_class = cls._PROVIDERS.get(provider_name)
        if provider_class is None:
            available = ", ".join(sorted(cls._PROVIDERS.keys())) if cls._PROVIDERS else "none"
            raise ValueError(
                f"Unsupported Splitter provider: '{provider_name}'. "
                f"Available providers: {available}. "
                "Provider implementations will be added in task B7.5."
            )

        try:
            return provider_class(settings=settings, **override_kwargs)
        except Exception as e:
            raise RuntimeError(
                f"Failed to instantiate Splitter provider '{provider_name}': {e}"
            ) from e

    @classmethod
    def list_providers(cls) -> list[str]:
        """返回已注册的 provider 名称（排序）。"""
        return sorted(cls._PROVIDERS.keys())


_register_builtin_providers()
