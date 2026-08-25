"""
Embedding 模块：向量化服务的抽象接口、工厂与各 provider 实现。
"""

from src.libs.embedding.azure_embedding import AzureEmbedding
from src.libs.embedding.base_embedding import BaseEmbedding
from src.libs.embedding.bge_embedding import BGEEmbedding
from src.libs.embedding.embedding_factory import EmbeddingFactory
from src.libs.embedding.ollama_embedding import OllamaEmbedding
from src.libs.embedding.openai_embedding import OpenAIEmbedding
from src.libs.embedding.siliconflow_embedding import SiliconFlowEmbedding

# 工厂自带 openai / azure / ollama，这里补上剩下两个 provider
EmbeddingFactory.register_provider("bge", BGEEmbedding)
EmbeddingFactory.register_provider("siliconflow", SiliconFlowEmbedding)

__all__ = [
    "BaseEmbedding",
    "EmbeddingFactory",
    "OpenAIEmbedding",
    "AzureEmbedding",
    "OllamaEmbedding",
    "BGEEmbedding",
    "SiliconFlowEmbedding",
]
