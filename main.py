"""RAG-MCP-SERVER 入口：由 claude_desktop_config.json 以 `python main.py` 启动。

这里只加载配置并初始化日志；stdio 协议循环在 src/mcp_server/server.py。
"""

import sys
from pathlib import Path

from src.core.settings import SettingsError, load_settings
from src.observability.logger import get_logger


def main() -> int:
    """加载配置并初始化日志，返回退出码（0 成功，非 0 失败）。"""
    print("RAG-MCP-SERVER - Starting...")

    settings_path = Path("config/settings.yaml")
    try:
        settings = load_settings(settings_path)
    except SettingsError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    logger = get_logger(log_level=settings.observability.log_level)
    logger.info("Settings loaded successfully.")
    logger.info("MCP Server will be implemented in Phase E.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
