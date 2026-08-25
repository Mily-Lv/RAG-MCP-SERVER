"""MCP 工具定义：暴露给 MCP Client 的三个工具。"""

from src.mcp_server.tools.query_knowledge_hub import (
    TOOL_DESCRIPTION as QUERY_KNOWLEDGE_HUB_DESCRIPTION,
)
from src.mcp_server.tools.query_knowledge_hub import (
    TOOL_INPUT_SCHEMA as QUERY_KNOWLEDGE_HUB_SCHEMA,
)
from src.mcp_server.tools.query_knowledge_hub import (
    TOOL_NAME as QUERY_KNOWLEDGE_HUB_NAME,
)
from src.mcp_server.tools.query_knowledge_hub import (
    QueryKnowledgeHubTool,
    query_knowledge_hub_handler,
)
from src.mcp_server.tools.query_knowledge_hub import (
    register_tool as register_query_knowledge_hub,
)

__all__ = [
    "QUERY_KNOWLEDGE_HUB_NAME",
    "QUERY_KNOWLEDGE_HUB_DESCRIPTION",
    "QUERY_KNOWLEDGE_HUB_SCHEMA",
    "QueryKnowledgeHubTool",
    "query_knowledge_hub_handler",
    "register_query_knowledge_hub",
]
