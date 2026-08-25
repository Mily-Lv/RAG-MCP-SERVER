"""CompositeEvaluator：同时跑多个 evaluator 并合并指标，由 evaluation.backends 驱动。"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

from src.libs.evaluator.base_evaluator import BaseEvaluator

logger = logging.getLogger(__name__)


class _BackendSettings:
    """把 evaluation.provider 指向单一 backend 的 settings 代理。

    EvaluatorFactory.create 根据 settings.evaluation.provider 分派，所以组合多个
    backend 就是把同一份 settings 配上不同 provider 递给 factory。backends 置空，
    避免子 evaluator 递归回 CompositeEvaluator。
    """

    def __init__(self, settings: Any, backend_name: str) -> None:
        self._settings = settings
        evaluation = getattr(settings, "evaluation", None)
        self.evaluation = _BackendEvaluationSettings(evaluation, backend_name)

    def __getattr__(self, name: str) -> Any:
        # 仅当实例上没有该属性时才会进入，透传给真实 settings
        return getattr(self._settings, name)


class _BackendEvaluationSettings:
    """evaluation 子配置：覆盖 provider，且不带 backends。"""

    def __init__(self, evaluation: Any, backend_name: str) -> None:
        self._evaluation = evaluation
        self.enabled = True
        self.provider = backend_name
        # 各 backend 自行从这份共享列表里挑出属于自己的指标
        self.metrics = list(getattr(evaluation, "metrics", []) or [])
        self.backends: list[str] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self._evaluation, name)


class CompositeEvaluator(BaseEvaluator):
    """组合多个 evaluator 并合并指标。

    所有子 evaluator 收到相同参数；指标同名时后者覆盖前者并告警。单个子
    evaluator 失败只记日志，其余继续执行；全部失败才招 RuntimeError。
    """

    def __init__(
        self,
        evaluators: Sequence[BaseEvaluator] | None = None,
        settings: Any = None,
        **kwargs: Any,
    ) -> None:
        """evaluators 为 None 时从 settings.evaluation.backends 构建；一个都没有则报错。"""
        self.settings = settings
        self.kwargs = kwargs

        if evaluators is not None:
            self._evaluators: list[BaseEvaluator] = list(evaluators)
        else:
            self._evaluators = self._build_from_settings(settings, **kwargs)

        if not self._evaluators:
            raise ValueError(
                "CompositeEvaluator requires at least one sub-evaluator. "
                "Provide evaluators directly or configure "
                "'evaluation.backends' in settings.yaml."
            )

        logger.info(
            "CompositeEvaluator initialised with %d evaluator(s): %s",
            len(self._evaluators),
            [type(e).__name__ for e in self._evaluators],
        )

    @property
    def evaluators(self) -> list[BaseEvaluator]:
        """返回已组合的 evaluator 列表。"""
        return list(self._evaluators)

    def evaluate(
        self,
        query: str,
        retrieved_chunks: list[Any],
        generated_answer: str | None = None,
        ground_truth: Any | None = None,
        trace: Any | None = None,
        **kwargs: Any,
    ) -> dict[str, float]:
        """跑全部子 evaluator 并合并指标；全部失败时招 RuntimeError。"""
        self.validate_query(query)
        self.validate_retrieved_chunks(retrieved_chunks)

        merged: dict[str, float] = {}
        errors: list[str] = []

        for evaluator in self._evaluators:
            name = type(evaluator).__name__
            try:
                metrics = evaluator.evaluate(
                    query=query,
                    retrieved_chunks=retrieved_chunks,
                    generated_answer=generated_answer,
                    ground_truth=ground_truth,
                    trace=trace,
                    **kwargs,
                )
                for key, value in metrics.items():
                    if key in merged:
                        logger.warning(
                            "Metric '%s' produced by multiple evaluators; "
                            "overwriting with value from %s",
                            key,
                            name,
                        )
                    merged[key] = value

                logger.debug(
                    "%s produced %d metric(s): %s",
                    name,
                    len(metrics),
                    list(metrics.keys()),
                )

            except Exception as exc:
                msg = f"{name} failed: {exc}"
                logger.warning(msg)
                errors.append(msg)

        if not merged and errors:
            raise RuntimeError(
                "All sub-evaluators failed:\n" + "\n".join(errors)
            )

        return merged


    @staticmethod
    def _build_from_settings(
        settings: Any,
        **kwargs: Any,
    ) -> list[BaseEvaluator]:
        """根据 settings.evaluation.backends 构建子 evaluator，单个 backend 加载失败只告警。"""
        if settings is None:
            return []

        evaluation = getattr(settings, "evaluation", None)
        if evaluation is None:
            return []

        backends = getattr(evaluation, "backends", None)
        if not backends:
            return []

        from src.libs.evaluator.evaluator_factory import EvaluatorFactory

        evaluators: list[BaseEvaluator] = []
        for backend_name in backends:
            backend_name = str(backend_name).strip().lower()
            if backend_name in {"composite", "none", "disabled"}:
                continue  # 避免递归与空实现

            try:
                sub_settings = _BackendSettings(settings, backend_name)
                evaluator = EvaluatorFactory.create(sub_settings, **kwargs)
                evaluators.append(evaluator)
                logger.info("CompositeEvaluator: loaded backend '%s'", backend_name)
            except Exception as exc:
                logger.warning(
                    "CompositeEvaluator: failed to load backend '%s': %s",
                    backend_name,
                    exc,
                )

        return evaluators
