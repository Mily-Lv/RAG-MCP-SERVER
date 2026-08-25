"""MCP 协议处理器：工具注册、JSON-RPC 错误码与能力协商。

注意本模块使用 mcp 1.x 的字段命名（CallToolResult.isError、Tool.inputSchema、
Server.list_tools()）。mcp 2.x 将它们改名为 is_error / input_schema 并移除了
Server.list_tools()，因此 pyproject 把 mcp 锁在 <2.0，升级前需先移植本包。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from mcp import types
from mcp.server.lowlevel import Server

from src.observability.logger import get_logger


class JSONRPCErrorCodes:
    """标准 JSON-RPC 2.0 错误码。"""

    PARSE_ERROR = -32700
    INVALID_REQUEST = -32600
    METHOD_NOT_FOUND = -32601
    INVALID_PARAMS = -32602
    INTERNAL_ERROR = -32603


@dataclass
class ToolDefinition:
    """一个 MCP 工具的定义。"""

    name: str
    description: str
    input_schema: dict[str, Any]
    handler: Callable[..., Any]


@dataclass
class ProtocolHandler:
    """管理 MCP 工具的注册、执行与能力声明。"""

    server_name: str
    server_version: str
    tools: dict[str, ToolDefinition] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """数据类初始化后建立 logger。"""
        self._logger = get_logger(log_level="INFO")

    def register_tool(
        self,
        name: str,
        description: str,
        input_schema: dict[str, Any],
        handler: Callable[..., Any],
    ) -> None:
        """注册一个工具，重名直接报错。

        Args:
            name: 工具唯一名称。
            description: 面向 MCP Client 的工具说明。
            input_schema: 输入参数的 JSON Schema。
            handler: 执行工具逻辑的异步函数。
        """
        if name in self.tools:
            raise ValueError(f"Tool '{name}' is already registered")

        self.tools[name] = ToolDefinition(
            name=name,
            description=description,
            input_schema=input_schema,
            handler=handler,
        )
        self._logger.info("Registered tool: %s", name)

    def get_tool_schemas(self) -> list[types.Tool]:
        """返回 tools/list 响应所需的 Tool 列表。"""
        return [
            types.Tool(
                name=tool.name,
                description=tool.description,
                inputSchema=tool.input_schema,
            )
            for tool in self.tools.values()
        ]

    async def execute_tool(
        self, name: str, arguments: dict[str, Any]
    ) -> types.CallToolResult:
        """按名称执行工具，异常统一转成 isError 结果而非向上抛出。"""
        if name not in self.tools:
            self._logger.warning("Tool not found: %s", name)
            return types.CallToolResult(
                content=[
                    types.TextContent(
                        type="text",
                        text=f"Error: Tool '{name}' not found",
                    )
                ],
                isError=True,
            )

        tool = self.tools[name]
        try:
            self._logger.info("Executing tool: %s", name)
            result = await tool.handler(**arguments)

            # handler 可能返回 CallToolResult、字符串、内容块列表或其他对象。
            if isinstance(result, types.CallToolResult):
                return result
            if isinstance(result, str):
                return types.CallToolResult(
                    content=[types.TextContent(type="text", text=result)],
                    isError=False,
                )
            if isinstance(result, list):
                return types.CallToolResult(content=result, isError=False)
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=str(result))],
                isError=False,
            )

        except TypeError as e:
            self._logger.error("Invalid params for tool %s: %s", name, e)
            return types.CallToolResult(
                content=[
                    types.TextContent(
                        type="text",
                        text=f"Error: Invalid parameters - {e}",
                    )
                ],
                isError=True,
            )
        except Exception:
            # 只把通用错误文案返回给 Client，堆栈仅进日志，避免泄露内部细节。
            self._logger.exception("Internal error executing tool %s", name)
            return types.CallToolResult(
                content=[
                    types.TextContent(
                        type="text",
                        text=f"Error: Internal server error while executing '{name}'",
                    )
                ],
                isError=True,
            )

    def get_capabilities(self) -> dict[str, Any]:
        """返回 initialize 响应中的服务器能力。"""
        return {
            "tools": {} if self.tools else {},
        }


def _register_default_tools(protocol_handler: ProtocolHandler) -> None:
    """注册三个默认 MCP 工具，已注册的跳过。"""
    from src.mcp_server.tools.query_knowledge_hub import TOOL_NAME as QUERY_TOOL_NAME
    from src.mcp_server.tools.query_knowledge_hub import register_tool as register_query_tool
    if QUERY_TOOL_NAME not in protocol_handler.tools:
        register_query_tool(protocol_handler)

    from src.mcp_server.tools.list_collections import TOOL_NAME as LIST_TOOL_NAME
    from src.mcp_server.tools.list_collections import register_tool as register_list_tool
    if LIST_TOOL_NAME not in protocol_handler.tools:
        register_list_tool(protocol_handler)

    from src.mcp_server.tools.get_document_summary import TOOL_NAME as SUMMARY_TOOL_NAME
    from src.mcp_server.tools.get_document_summary import register_tool as register_summary_tool
    if SUMMARY_TOOL_NAME not in protocol_handler.tools:
        register_summary_tool(protocol_handler)


def create_mcp_server(
    server_name: str,
    server_version: str,
    protocol_handler: ProtocolHandler | None = None,
    register_tools: bool | None = None,
) -> Server:
    """创建低层 MCP Server 并挂上 tools/list 与 tools/call 处理器。

    Args:
        server_name: 服务器名称。
        server_version: 版本字符串。
        protocol_handler: 可选的预置处理器，为 None 时新建。
        register_tools: 是否注册默认工具。None 表示仅当本函数自建处理器时注册，
            这样调用方自带的处理器保持其原有工具集；显式传 True 则补齐缺失的
            默认工具而不会因重名报错。
    """
    handler_was_supplied = protocol_handler is not None
    if protocol_handler is None:
        protocol_handler = ProtocolHandler(
            server_name=server_name,
            server_version=server_version,
        )

    # 默认（None）语义是"仅当处理器由本函数创建时注册"——调用方提供的处理器
    # 被视为权威配置，不擅自往里塞工具。
    if register_tools is None:
        register_tools = not handler_was_supplied
    if register_tools:
        _register_default_tools(protocol_handler)

    server = Server(server_name)

    @server.list_tools()
    async def handle_list_tools() -> list[types.Tool]:
        """处理 tools/list 请求。"""
        return protocol_handler.get_tool_schemas()

    @server.call_tool()
    async def handle_call_tool(
        name: str, arguments: dict[str, Any]
    ) -> types.CallToolResult:
        """处理 tools/call 请求。"""
        return await protocol_handler.execute_tool(name, arguments)

    # 挂在 server 上供 get_protocol_handler 取回。
    server._protocol_handler = protocol_handler  # type: ignore[attr-defined]

    return server


def get_protocol_handler(server: Server) -> ProtocolHandler:
    """取出 create_mcp_server 挂在 server 上的 ProtocolHandler。"""
    return server._protocol_handler  # type: ignore[attr-defined]
