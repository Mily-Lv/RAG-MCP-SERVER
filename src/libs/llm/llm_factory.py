"""LLM 工厂：根据 settings 中的 provider 名实例化文本 LLM 或 Vision LLM。"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.libs.llm.base_llm import BaseLLM
from src.libs.llm.base_vision_llm import BaseVisionLLM

if TYPE_CHECKING:
    from src.core.settings import Settings


# 在模块加载时注册 Vision LLM provider
def _register_vision_providers() -> None:
    """在模块导入时注册 Vision LLM provider；依赖缺失时跳过而不中断导入。"""
    try:
        from src.libs.llm.azure_vision_llm import AzureVisionLLM
        from src.libs.llm.llm_factory import LLMFactory
        LLMFactory.register_vision_provider("azure", AzureVisionLLM)
    except ImportError:
        pass

    try:
        from src.libs.llm.llm_factory import LLMFactory
        from src.libs.llm.openai_vision_llm import OpenAIVisionLLM
        LLMFactory.register_vision_provider("openai", OpenAIVisionLLM)
    except ImportError:
        pass


class LLMFactory:
    """按 settings.yaml 中的 provider 名创建 LLM 实例；文本与 Vision 使用两个独立注册表。"""

    # provider 名 -> 文本 LLM 实现类
    _PROVIDERS: dict[str, type[BaseLLM]] = {}

    # provider 名 -> Vision LLM 实现类
    _VISION_PROVIDERS: dict[str, type[BaseVisionLLM]] = {}

    @classmethod
    def register_provider(cls, name: str, provider_class: type[BaseLLM]) -> None:
        """注册文本 LLM 实现；provider_class 必须继承 BaseLLM。"""
        if not issubclass(provider_class, BaseLLM):
            raise ValueError(
                f"Provider class {provider_class.__name__} must inherit from BaseLLM"
            )
        cls._PROVIDERS[name.lower()] = provider_class

    @classmethod
    def create(cls, settings: Settings, **override_kwargs: Any) -> BaseLLM:
        """根据 settings.llm.provider 创建文本 LLM 实例，override_kwargs 可覆盖配置值。"""
        try:
            provider_name = settings.llm.provider.lower()
        except AttributeError as e:
            raise ValueError(
                "Missing required configuration: settings.llm.provider. "
                "Please ensure 'llm.provider' is specified in settings.yaml"
            ) from e

        # 从注册表查找实现类
        provider_class = cls._PROVIDERS.get(provider_name)

        if provider_class is None:
            available = ", ".join(sorted(cls._PROVIDERS.keys())) if cls._PROVIDERS else "none"
            raise ValueError(
                f"Unsupported LLM provider: '{provider_name}'. "
                f"Available providers: {available}. "
                f"Provider implementations will be added in tasks B7.1-B7.2."
            )

        # provider 类统一接受 settings 与可选 kwargs
        try:
            return provider_class(settings=settings, **override_kwargs)
        except Exception as e:
            raise RuntimeError(
                f"Failed to instantiate LLM provider '{provider_name}': {e}"
            ) from e

    @classmethod
    def list_providers(cls) -> list[str]:
        """返回已注册的文本 LLM provider 名（已排序）。"""
        return sorted(cls._PROVIDERS.keys())

    @classmethod
    def register_vision_provider(
        cls,
        name: str,
        provider_class: type[BaseVisionLLM]
    ) -> None:
        """注册 Vision LLM 实现；provider_class 必须继承 BaseVisionLLM。"""
        if not issubclass(provider_class, BaseVisionLLM):
            raise ValueError(
                f"Provider class {provider_class.__name__} must inherit from BaseVisionLLM"
            )
        cls._VISION_PROVIDERS[name.lower()] = provider_class

    @classmethod
    def create_vision_llm(
        cls,
        settings: Settings,
        **override_kwargs: Any
    ) -> BaseVisionLLM:
        """创建 Vision LLM 实例；优先读 settings.vision_llm.provider，缺失时回退到 llm.provider。"""
        try:
            if hasattr(settings, 'vision_llm') and hasattr(settings.vision_llm, 'provider'):
                provider_name = settings.vision_llm.provider.lower()
            elif hasattr(settings, 'llm') and hasattr(settings.llm, 'provider'):
                provider_name = settings.llm.provider.lower()
            else:
                raise AttributeError("No vision_llm or llm provider configuration found")
        except AttributeError as e:
            raise ValueError(
                "Missing required configuration: settings.vision_llm.provider or settings.llm.provider. "
                "Please ensure 'vision_llm.provider' or 'llm.provider' is specified in settings.yaml"
            ) from e

        # 从 Vision 注册表查找实现类
        provider_class = cls._VISION_PROVIDERS.get(provider_name)

        if provider_class is None:
            available = ", ".join(sorted(cls._VISION_PROVIDERS.keys())) if cls._VISION_PROVIDERS else "none"
            raise ValueError(
                f"Unsupported Vision LLM provider: '{provider_name}'. "
                f"Available Vision LLM providers: {available}. "
                f"Vision LLM implementations will be added in tasks B9+."
            )

        try:
            return provider_class(settings=settings, **override_kwargs)
        except Exception as e:
            raise RuntimeError(
                f"Failed to instantiate Vision LLM provider '{provider_name}': {e}"
            ) from e

    @classmethod
    def list_vision_providers(cls) -> list[str]:
        """返回已注册的 Vision LLM provider 名（已排序）。"""
        return sorted(cls._VISION_PROVIDERS.keys())


_register_vision_providers()
