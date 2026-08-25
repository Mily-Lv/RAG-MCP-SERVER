"""把已完成的 TraceContext 追写到 logs/traces.jsonl。

有意与 logging 模块解耦：trace 落盘是 Dashboard 的数据源，需要可预测且可测试。
"""

import json
import logging
from pathlib import Path

from src.core.settings import resolve_path
from src.core.trace.trace_context import TraceContext

logger = logging.getLogger(__name__)

# 默认路径转绝对路径，不受当前工作目录影响
_DEFAULT_TRACES_PATH = resolve_path("logs/traces.jsonl")


class TraceCollector:
    """将 trace 以每行一条 JSON 追写入文件，父目录自动创建。"""

    def __init__(self, traces_path: str | Path = _DEFAULT_TRACES_PATH) -> None:
        self._path = Path(traces_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)

    def collect(self, trace: TraceContext) -> None:
        """写入一条 trace。

        未调过 finish() 的 trace 会先自动 finish，保证输出总带耗时；写失败只记日志
        不往上抛，trace 落盘不应影响主链路。
        """
        if trace.finished_at is None:
            trace.finish()

        line = json.dumps(trace.to_dict(), ensure_ascii=False)
        try:
            with self._path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        except OSError:
            logger.exception("Failed to write trace %s", trace.trace_id)

    @property
    def path(self) -> Path:
        """traces 文件的实际路径。"""
        return self._path
