"""Unit tests for CompositeEvaluator."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest

from src.libs.evaluator.base_evaluator import BaseEvaluator
from src.observability.evaluation.composite_evaluator import CompositeEvaluator


class FakeEvaluatorA(BaseEvaluator):
    """Fake evaluator returning fixed metrics."""

    def evaluate(
        self,
        query: str,
        retrieved_chunks: list[Any],
        generated_answer: str | None = None,
        ground_truth: Any | None = None,
        trace: Any | None = None,
        **kwargs: Any,
    ) -> dict[str, float]:
        return {"hit_rate": 1.0, "mrr": 0.5}


class FakeEvaluatorB(BaseEvaluator):
    """Fake evaluator returning different metrics."""

    def evaluate(
        self,
        query: str,
        retrieved_chunks: list[Any],
        generated_answer: str | None = None,
        ground_truth: Any | None = None,
        trace: Any | None = None,
        **kwargs: Any,
    ) -> dict[str, float]:
        return {"faithfulness": 0.92, "answer_relevancy": 0.88}


class FailingEvaluator(BaseEvaluator):
    """Evaluator that always raises."""

    def evaluate(
        self,
        query: str,
        retrieved_chunks: list[Any],
        generated_answer: str | None = None,
        ground_truth: Any | None = None,
        trace: Any | None = None,
        **kwargs: Any,
    ) -> dict[str, float]:
        raise RuntimeError("I always fail")


class TestCompositeEvaluatorInit:
    """Tests for CompositeEvaluator initialisation."""

    def test_init_with_evaluators(self) -> None:
        composite = CompositeEvaluator(evaluators=[FakeEvaluatorA(), FakeEvaluatorB()])
        assert len(composite.evaluators) == 2

    def test_init_empty_evaluators_raises(self) -> None:
        with pytest.raises(ValueError, match="at least one sub-evaluator"):
            CompositeEvaluator(evaluators=[])

    def test_init_no_evaluators_no_settings_raises(self) -> None:
        with pytest.raises(ValueError, match="at least one sub-evaluator"):
            CompositeEvaluator(evaluators=None, settings=None)


class TestCompositeEvaluatorEvaluate:
    """Tests for evaluate() method."""

    def test_merge_metrics_from_two_evaluators(self) -> None:
        composite = CompositeEvaluator(evaluators=[FakeEvaluatorA(), FakeEvaluatorB()])

        metrics = composite.evaluate(
            query="test query",
            retrieved_chunks=[{"id": "c1"}],
            generated_answer="answer",
            ground_truth=["c1"],
        )

        assert metrics == {
            "hit_rate": 1.0,
            "mrr": 0.5,
            "faithfulness": 0.92,
            "answer_relevancy": 0.88,
        }

    def test_partial_failure_returns_successful_metrics(self) -> None:
        composite = CompositeEvaluator(
            evaluators=[FakeEvaluatorA(), FailingEvaluator()]
        )

        metrics = composite.evaluate(
            query="test",
            retrieved_chunks=[{"id": "c1"}],
        )

        # FakeEvaluatorA succeeded, FailingEvaluator silently failed
        assert metrics == {"hit_rate": 1.0, "mrr": 0.5}

    def test_all_fail_raises_runtime_error(self) -> None:
        composite = CompositeEvaluator(evaluators=[FailingEvaluator()])

        with pytest.raises(RuntimeError, match="All sub-evaluators failed"):
            composite.evaluate(query="test", retrieved_chunks=[{"id": "c1"}])

    def test_duplicate_metric_key_last_wins(self) -> None:
        """When two evaluators produce the same key, the later one wins."""

        class EvalOverride(BaseEvaluator):
            def evaluate(self, query, retrieved_chunks, **kwargs):
                return {"hit_rate": 0.99}

        composite = CompositeEvaluator(
            evaluators=[FakeEvaluatorA(), EvalOverride()]
        )

        metrics = composite.evaluate(query="test", retrieved_chunks=[{"id": "c1"}])

        assert metrics["hit_rate"] == 0.99  # overridden
        assert metrics["mrr"] == 0.5  # from FakeEvaluatorA

    def test_validate_empty_query_raises(self) -> None:
        composite = CompositeEvaluator(evaluators=[FakeEvaluatorA()])

        with pytest.raises(ValueError, match="Query cannot be empty"):
            composite.evaluate(query="  ", retrieved_chunks=[{"id": "c1"}])

    def test_validate_empty_chunks_raises(self) -> None:
        composite = CompositeEvaluator(evaluators=[FakeEvaluatorA()])

        with pytest.raises(ValueError, match="retrieved_chunks cannot be empty"):
            composite.evaluate(query="test", retrieved_chunks=[])


class TestCompositeEvaluatorFactory:
    """Tests for factory integration."""

    def test_factory_creates_composite(self) -> None:
        from src.libs.evaluator.evaluator_factory import EvaluatorFactory

        settings = MagicMock()
        settings.evaluation.enabled = True
        settings.evaluation.provider = "composite"
        settings.evaluation.metrics = ["hit_rate", "mrr"]
        settings.evaluation.backends = ["custom"]

        evaluator = EvaluatorFactory.create(settings)
        assert isinstance(evaluator, CompositeEvaluator)

    def test_config_driven_with_custom_backend(self) -> None:
        settings = MagicMock()
        settings.evaluation.enabled = True
        settings.evaluation.provider = "composite"
        settings.evaluation.metrics = ["hit_rate", "mrr"]
        settings.evaluation.backends = ["custom"]

        composite = CompositeEvaluator(settings=settings)
        assert len(composite.evaluators) >= 1

        metrics = composite.evaluate(
            query="test",
            retrieved_chunks=[{"id": "c1"}],
            ground_truth=["c1"],
        )
        assert "hit_rate" in metrics


class TestCompositeEvaluatorFromRealSettings:
    """Composition must work from a real (frozen) EvaluationSettings object.

    Regression guard: `backends` was missing from EvaluationSettings, so
    `provider: composite` in settings.yaml could never build sub-evaluators and
    always raised "requires at least one sub-evaluator".
    """

    @staticmethod
    def _settings(**overrides):
        from src.core.settings import EvaluationSettings

        defaults = dict(
            enabled=True,
            provider="composite",
            metrics=["hit_rate", "mrr", "faithfulness", "context_precision"],
            backends=["custom", "ragas"],
        )
        defaults.update(overrides)

        class _Settings:
            def __init__(self, evaluation):
                self.evaluation = evaluation

        return _Settings(EvaluationSettings(**defaults))

    def test_builds_both_backends(self) -> None:
        composite = CompositeEvaluator(settings=self._settings())
        names = sorted(type(e).__name__ for e in composite.evaluators)
        assert names == ["CustomEvaluator", "RagasEvaluator"]

    def test_each_backend_takes_only_its_own_metrics(self) -> None:
        composite = CompositeEvaluator(settings=self._settings())
        by_name = {type(e).__name__: e for e in composite.evaluators}

        assert by_name["CustomEvaluator"].metrics == ["hit_rate", "mrr"]
        assert by_name["RagasEvaluator"]._metric_names == [
            "faithfulness",
            "context_precision",
        ]

    def test_factory_returns_composite_for_real_settings(self) -> None:
        from src.libs.evaluator.evaluator_factory import EvaluatorFactory

        evaluator = EvaluatorFactory.create(self._settings())
        assert isinstance(evaluator, CompositeEvaluator)

    def test_empty_backends_fails_with_actionable_message(self) -> None:
        with pytest.raises(ValueError, match="evaluation.backends"):
            CompositeEvaluator(settings=self._settings(backends=[]))

    def test_composite_backend_name_is_ignored_to_avoid_recursion(self) -> None:
        composite = CompositeEvaluator(
            settings=self._settings(backends=["composite", "custom"])
        )
        assert [type(e).__name__ for e in composite.evaluators] == ["CustomEvaluator"]


class TestCustomEvaluatorMetricFiltering:
    """CustomEvaluator tolerates a shared metrics list but not a bad explicit one."""

    def test_settings_metrics_are_filtered_to_supported(self) -> None:
        from src.core.settings import EvaluationSettings
        from src.libs.evaluator.custom_evaluator import CustomEvaluator

        class _Settings:
            evaluation = EvaluationSettings(
                enabled=True,
                provider="custom",
                metrics=["hit_rate", "faithfulness"],
            )

        assert CustomEvaluator(settings=_Settings()).metrics == ["hit_rate"]

    def test_explicit_unsupported_metric_still_raises(self) -> None:
        from src.libs.evaluator.custom_evaluator import CustomEvaluator

        with pytest.raises(ValueError, match="Unsupported custom metrics"):
            CustomEvaluator(metrics=["faithfulness"])
