"""日志工具：人读日志器，以及写入 logs/traces.jsonl 的 JSON Lines trace 日志器。"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.core.settings import resolve_path

# 解析为绝对路径，使输出不受进程 CWD 影响
_DEFAULT_TRACES_PATH = resolve_path("logs/traces.jsonl")


def get_logger(name: str = "rag-mcp-server", log_level: str | None = None) -> logging.Logger:
    """返回写 stderr 的人读日志器，log_level 缺省为 INFO。"""

    if log_level:
        level = getattr(logging, log_level.upper(), logging.INFO)
    else:
        level = logging.INFO

    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        stream=sys.stderr,
    )

    # httpx 的 INFO 日志会打印带凭证的 endpoint URL
    logging.getLogger("httpx").setLevel(logging.WARNING)

    return logging.getLogger(name)


class JSONFormatter(logging.Formatter):
    """每条日志输出一行 JSON。

    timestamp / level / logger / message 必有，exc_info 存在时附加 exception；
    调用方通过 extra= 附加的字段并入顶层。
    """

    _INTERNAL_ATTRS = frozenset({
        "args", "created", "exc_info", "exc_text", "filename",
        "funcName", "levelname", "levelno", "lineno", "module",
        "msecs", "message", "msg", "name", "pathname", "process",
        "processName", "relativeCreated", "stack_info", "thread",
        "threadName", "taskName",
    })

    def format(self, record: logging.LogRecord) -> str:  # noqa: D401
        """将日志记录序列化为单行 JSON。"""
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        for key, val in record.__dict__.items():
            if key not in self._INTERNAL_ATTRS and key not in payload:
                try:
                    json.dumps(val)  # 不可序列化的值降级为 str，不能让日志本身抛错
                    payload[key] = val
                except (TypeError, ValueError):
                    payload[key] = str(val)

        if record.exc_info and record.exc_info[0] is not None:
            payload["exception"] = self.formatException(record.exc_info)

        return json.dumps(payload, ensure_ascii=False)


def get_trace_logger(
    traces_path: str | Path = _DEFAULT_TRACES_PATH,
    *,
    name: str = "rag-mcp-server.trace",
) -> logging.Logger:
    """返回以追加模式写 JSON Lines 到 traces_path 的 logger，父目录自动创建。"""
    path = Path(traces_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    # 同名 logger 是全局单例，重复调用不能叠加 handler
    if not logger.handlers:
        handler = logging.FileHandler(path, encoding="utf-8")
        handler.setFormatter(JSONFormatter())
        logger.addHandler(handler)
        logger.propagate = False  # trace 不回显到控制台

    return logger


def write_trace(
    trace_dict: dict[str, Any],
    traces_path: str | Path = _DEFAULT_TRACES_PATH,
) -> None:
    """将一个 trace dict 追加为一行 JSON。

    绕过 logging 直写文件，以保证输出与 TraceCollector 完全一致。
    """
    path = Path(traces_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    line = json.dumps(trace_dict, ensure_ascii=False)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")
