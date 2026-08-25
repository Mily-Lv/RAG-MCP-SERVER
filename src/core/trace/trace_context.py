"""贯穿各阶段的 trace 上下文。

to_dict() 得到写入 logs/traces.jsonl 的一条记录：顶层是 trace_id / trace_type
（query 或 ingestion）/ status / total_elapsed_ms，stages 为有序阶段列表，每阶段
包含 stage / timestamp / elapsed_ms / data。Dashboard 与 TraceService 依赖这个结构。
"""

import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal


@dataclass
class TraceContext:
    """单次请求范围内的 trace，记录各阶段载荷与耗时。

    时间戳字段为 ISO-8601；finished_at 在调用 finish() 前为 None。
    """

    trace_type: Literal["query", "ingestion"] = "query"
    trace_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    started_at: str = field(default_factory=lambda: datetime.now().astimezone().isoformat())
    finished_at: str | None = field(default=None)
    status: str = "success"
    stages: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    # 耗时一律用单调时钟计算，避开系统时间跳变；不进入 repr。
    _start_mono: float = field(default_factory=time.monotonic, repr=False)
    _finish_mono: float | None = field(default=None, repr=False)
    _stage_timings: dict[str, float] = field(default_factory=dict, repr=False)

    def record_stage(
        self,
        stage_name: str,
        data: dict[str, Any],
        elapsed_ms: float | None = None,
    ) -> None:
        """记录一个阶段。

        参数：
            stage_name: 阶段名，如 "dense_retrieval"
            data: 阶段自定义载荷
            elapsed_ms: 已算好的耗时；为 None 时不写入该字段
        """
        entry: dict[str, Any] = {
            "stage": stage_name,
            "timestamp": datetime.now().astimezone().isoformat(),
            "data": data,
        }
        if elapsed_ms is not None:
            entry["elapsed_ms"] = round(elapsed_ms, 2)
            self._stage_timings[stage_name] = elapsed_ms
        self.stages.append(entry)

    def finish(self) -> None:
        """标记 trace 结束，同时定住单调时钟与墙钟时间。"""
        self._finish_mono = time.monotonic()
        self.finished_at = datetime.now().astimezone().isoformat()

    def elapsed_ms(self, stage_name: str | None = None) -> float:
        """返回耗时（毫秒）。

        给 stage_name 则取该阶段耗时（未记录时抛 KeyError）；为 None 则取全链耗时，
        尚未 finish() 时算到当前时刻。
        """
        if stage_name is not None:
            if stage_name not in self._stage_timings:
                raise KeyError(f"Stage '{stage_name}' has no recorded timing")
            return self._stage_timings[stage_name]

        end = self._finish_mono if self._finish_mono is not None else time.monotonic()
        return (end - self._start_mono) * 1000.0

    def to_dict(self) -> dict[str, Any]:
        """序列化为可直接 json.dumps 的 dict。"""
        return {
            "trace_id": self.trace_id,
            "trace_type": self.trace_type,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "status": self.status,
            "total_elapsed_ms": round(self.elapsed_ms(), 2),
            "stages": list(self.stages),
            "metadata": dict(self.metadata),
        }

    def get_stage_data(self, stage_name: str) -> dict[str, Any] | None:
        """取指定阶段的 data；同名阶段取最后一次记录，找不到返回 None。"""
        for entry in reversed(self.stages):
            if entry.get("stage") == stage_name:
                return entry.get("data")
        return None
