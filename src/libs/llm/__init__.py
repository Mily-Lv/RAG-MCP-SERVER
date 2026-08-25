"""
LLM 模块：文本 LLM 与 Vision LLM 的抽象接口、工厂与各 provider 实现。
"""

from src.libs.llm.azure_llm import AzureLLM, AzureLLMError
from src.libs.llm.base_llm import BaseLLM, ChatResponse, Message
from src.libs.llm.base_vision_llm import BaseVisionLLM, ImageInput
from src.libs.llm.deepseek_llm import DeepSeekLLM, DeepSeekLLMError
from src.libs.llm.kimi_llm import KimiLLM, KimiLLMError
from src.libs.llm.kimi_vision_llm import KimiVisionLLM, KimiVisionLLMError
from src.libs.llm.llm_factory import LLMFactory
from src.libs.llm.ollama_llm import OllamaLLM, OllamaLLMError
from src.libs.llm.openai_llm import OpenAILLM, OpenAILLMError
from src.libs.llm.openai_vision_llm import OpenAIVisionLLM, OpenAIVisionLLMError

# 注册仅文本 LLM provider
LLMFactory.register_provider("openai", OpenAILLM)
LLMFactory.register_provider("azure", AzureLLM)
LLMFactory.register_provider("deepseek", DeepSeekLLM)
LLMFactory.register_provider("ollama", OllamaLLM)
LLMFactory.register_provider("kimi", KimiLLM)

# 注册 Vision LLM provider
LLMFactory.register_vision_provider("openai", OpenAIVisionLLM)
LLMFactory.register_vision_provider("kimi", KimiVisionLLM)

__all__ = [
    # 抽象基类
    "BaseLLM",
    "BaseVisionLLM",
    # 数据类型
    "ChatResponse",
    "Message",
    "ImageInput",
    # 工厂
    "LLMFactory",
    # 文本 LLM 实现
    "OpenAILLM",
    "OpenAILLMError",
    "AzureLLM",
    "AzureLLMError",
    "DeepSeekLLM",
    "DeepSeekLLMError",
    "OllamaLLM",
    "OllamaLLMError",
    "KimiLLM",
    "KimiLLMError",
    # Vision LLM 实现
    "OpenAIVisionLLM",
    "OpenAIVisionLLMError",
    "KimiVisionLLM",
    "KimiVisionLLMError",
]
