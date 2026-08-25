"""TraceService：读取并解析 logs/traces.jsonl 中的 trace。"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from src.core.settings import resolve_path

logger = logging.getLogger(__name__)

# 解析为绝对路径，使读取不受进程 CWD 影响
DEFAULT_TRACES_PATH = resolve_path("logs/traces.jsonl")


class TraceService:
    """只读查询 trace 的服务。每条 trace 的结构为 trace → stages[]。"""

    def __init__(self, traces_path: str | Path | None = None) -> None:
        self.traces_path = Path(traces_path) if traces_path else DEFAULT_TRACES_PATH

    def list_traces(
        self,
        trace_type: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """按开始时间倒序返回 trace。

        Args:
            trace_type: 按 trace_type 筛选（ingestion / query），None 为不筛选
            limit: 最多返回条数
        """
        traces = self._load_all()

        if trace_type:
            traces = [t for t in traces if t.get("trace_type") == trace_type]

        traces.sort(key=lambda t: t.get("started_at", ""), reverse=True)

        return traces[:limit]

    def get_trace(self, trace_id: str) -> dict[str, Any] | None:
        """按 trace_id 取单条 trace，不存在返回 None。"""
        for t in self._load_all():
            if t.get("trace_id") == trace_id:
                return t
        return None

    def get_stage_timings(self, trace: dict[str, Any]) -> list[dict[str, Any]]:
        """提取各阶段耗时，返回含 stage_name / elapsed_ms / data 的列表，保持原顺序。"""
        stages = trace.get("stages", [])
        timings: list[dict[str, Any]] = []
        for s in stages:
            # 保留内层 data 字典原样，不做扁平化，否则会与阶段字段重名
            stage_data = s.get("data", {})
            if not isinstance(stage_data, dict):
                stage_data = {}
            timings.append(
                {
                    "stage_name": s.get("stage"),
                    "elapsed_ms": s.get("elapsed_ms", 0),
                    "data": stage_data,
                }
            )
        return timings

    def _load_all(self) -> list[dict[str, Any]]:
        """逐行解析 JSONL，静默跳过格式错误的行。"""
        if not self.traces_path.exists():
            return []

        traces: list[dict[str, Any]] = []
        with self.traces_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    traces.append(json.loads(line))
                except json.JSONDecodeError:
                    logger.debug("Skipping malformed trace line: %s", line[:80])
        return traces
