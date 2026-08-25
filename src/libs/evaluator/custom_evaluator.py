"""轻量检索指标评估器：只算 hit_rate 与 mrr，确定性、无外部依赖。"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

from src.libs.evaluator.base_evaluator import BaseEvaluator


class CustomEvaluator(BaseEvaluator):
    """计算 hit_rate / mrr 的评估器。

    检索结果需带 id 字段，支持 id、chunk_id、document_id、doc_id 四种命名。
    """

    SUPPORTED_METRICS = {"hit_rate", "mrr"}
    _ID_FIELDS = ("id", "chunk_id", "document_id", "doc_id")

    def __init__(
        self,
        settings: Any = None,
        metrics: Sequence[str] | None = None,
        **kwargs: Any,
    ) -> None:
        self.settings = settings
        self.kwargs = kwargs

        if metrics is None:
            metrics = self._metrics_from_settings(settings)

        normalized = [str(metric).strip().lower() for metric in (metrics or [])]
        if not normalized:
            normalized = ["hit_rate", "mrr"]

        unsupported = [metric for metric in normalized if metric not in self.SUPPORTED_METRICS]
        if unsupported:
            raise ValueError(
                "Unsupported custom metrics: "
                f"{', '.join(unsupported)}. Supported: {', '.join(sorted(self.SUPPORTED_METRICS))}"
            )

        self.metrics = normalized

    def evaluate(
        self,
        query: str,
        retrieved_chunks: list[Any],
        generated_answer: str | None = None,
        ground_truth: Any | None = None,
        trace: Any | None = None,
        **kwargs: Any,
    ) -> dict[str, float]:
        """计算已配置的检索指标，返回指标名到分值的字典。"""
        self.validate_query(query)
        self.validate_retrieved_chunks(retrieved_chunks)

        retrieved_ids = self._extract_ids(retrieved_chunks, label="retrieved_chunks")
        ground_truth_ids = self._extract_ground_truth_ids(ground_truth)

        results: dict[str, float] = {}

        if "hit_rate" in self.metrics:
            results["hit_rate"] = self._compute_hit_rate(retrieved_ids, ground_truth_ids)
        if "mrr" in self.metrics:
            results["mrr"] = self._compute_mrr(retrieved_ids, ground_truth_ids)

        return results

    def _metrics_from_settings(self, settings: Any) -> list[str]:
        """从配置里挑出本后端支持的指标。

        与 RagasEvaluator 一致地过滤到 SUPPORTED_METRICS，这样共享的
        evaluation.metrics 列表里可以出现属于其他后端的指标而不报错。
        显式传入的 metrics= 仍严格校验——那是调用方写错了，不是配置共享。
        """
        if settings is None:
            return []
        metrics = getattr(getattr(settings, "evaluation", None), "metrics", None)
        if metrics is None:
            return []
        return [
            str(metric) for metric in metrics
            if str(metric).strip().lower() in self.SUPPORTED_METRICS
        ]

    def _extract_ground_truth_ids(self, ground_truth: Any | None) -> list[str]:
        """从 str / dict / list 等多种形态中提取标准答案 id。"""
        if ground_truth is None:
            return []
        if isinstance(ground_truth, str):
            return [ground_truth]
        if isinstance(ground_truth, dict):
            if "ids" in ground_truth and isinstance(ground_truth["ids"], list):
                return self._extract_ids(ground_truth["ids"], label="ground_truth.ids")
            return self._extract_ids([ground_truth], label="ground_truth")
        if isinstance(ground_truth, list):
            return self._extract_ids(ground_truth, label="ground_truth")

        raise ValueError(
            f"Unsupported ground_truth type: {type(ground_truth).__name__}. "
            "Expected str, dict, list, or None."
        )

    def _extract_ids(self, items: Iterable[Any], label: str) -> list[str]:
        """从字符串、dict 或对象中提取 id。"""
        ids: list[str] = []
        for index, item in enumerate(items):
            if isinstance(item, str):
                ids.append(item)
                continue
            if isinstance(item, dict):
                for field in self._ID_FIELDS:
                    if field in item:
                        ids.append(str(item[field]))
                        break
                else:
                    raise ValueError(
                        f"Missing id field in {label}[{index}]. "
                        f"Expected one of {', '.join(self._ID_FIELDS)}"
                    )
                continue
            if hasattr(item, "id"):
                ids.append(str(getattr(item, "id")))
                continue
            # 对象（如检索层的 RetrievalResult）把 id 暴露在其他属性名下而非 "id"。
            # 少了这一段，评估器会在每次查询上抛错，runner 又把异常吞掉，
            # 最终报告全为 0。
            for field in self._ID_FIELDS:
                value = getattr(item, field, None)
                if value:
                    ids.append(str(value))
                    break
            else:
                raise ValueError(
                    f"Unable to extract id from {label}[{index}] of type "
                    f"{type(item).__name__}. Expected one of "
                    f"{', '.join(self._ID_FIELDS)}"
                )

        return ids

    def _compute_hit_rate(self, retrieved_ids: Sequence[str], ground_truth_ids: Sequence[str]) -> float:
        """命中率（0/1 二值）。"""
        if not ground_truth_ids:
            return 0.0
        return 1.0 if any(item in ground_truth_ids for item in retrieved_ids) else 0.0

    def _compute_mrr(self, retrieved_ids: Sequence[str], ground_truth_ids: Sequence[str]) -> float:
        """首个命中位置的倒数（MRR）。"""
        if not ground_truth_ids:
            return 0.0
        for rank, item in enumerate(retrieved_ids, start=1):
            if item in ground_truth_ids:
                return 1.0 / rank
        return 0.0
