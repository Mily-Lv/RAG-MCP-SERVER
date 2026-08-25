"""Unit tests for the retrieval A/B experiment harness (scripts/experiment.py).

These cover the parts that decide whether an experiment result is trustworthy:
ground-truth matching, per-query metric maths, and variant -> settings mapping.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from src.core.settings import (
    EmbeddingSettings,
    EvaluationSettings,
    LLMSettings,
    ObservabilitySettings,
    RerankSettings,
    RetrievalSettings,
    Settings,
    VectorStoreSettings,
)
from src.core.types import RetrievalResult

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_experiment_module():
    """Import scripts/experiment.py, which is a script rather than a package."""
    path = _REPO_ROOT / "scripts" / "experiment.py"
    spec = importlib.util.spec_from_file_location("experiment_harness", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["experiment_harness"] = module
    spec.loader.exec_module(module)
    return module


exp = _load_experiment_module()


def _result(chunk_id: str, text: str = "", **metadata) -> RetrievalResult:
    return RetrievalResult(
        chunk_id=chunk_id, score=0.5, text=text, metadata=dict(metadata)
    )


def _settings(**overrides) -> Settings:
    base = Settings(
        llm=LLMSettings(provider="openai", model="m", temperature=0.0, max_tokens=16),
        embedding=EmbeddingSettings(provider="openai", model="e", dimensions=8),
        vector_store=VectorStoreSettings(
            provider="chroma", persist_directory="./x", collection_name="default"
        ),
        retrieval=RetrievalSettings(
            dense_top_k=20, sparse_top_k=20, fusion_top_k=10, rrf_k=60
        ),
        rerank=RerankSettings(enabled=False, provider="llm", model="r", top_k=5),
        evaluation=EvaluationSettings(enabled=True, provider="custom", metrics=["mrr"]),
        observability=ObservabilitySettings(
            log_level="INFO",
            trace_enabled=False,
            trace_file="./t.jsonl",
            structured_logging=False,
        ),
    )
    return base if not overrides else base.__class__(**{**base.__dict__, **overrides})


class TestGroundTruthMatching:
    def test_matches_by_chunk_id(self):
        case = exp.TestCase(query="q", expected_chunk_ids=["a_1"])
        assert exp.is_relevant(_result("a_1"), case) is True
        assert exp.is_relevant(_result("a_2"), case) is False

    def test_matches_by_source_basename(self):
        case = exp.TestCase(query="q", expected_sources=["docs/guide.pdf"])
        hit = _result("c", source_path="/tmp/whatever/guide.pdf")
        assert exp.is_relevant(hit, case) is True
        assert exp.is_relevant(_result("c", source_path="other.pdf"), case) is False

    def test_original_filename_wins_over_temp_path(self):
        """Dashboard uploads record a temp path; original_filename is preferred."""
        case = exp.TestCase(query="q", expected_sources=["pricing.pdf"])
        hit = _result("c", source_path="/tmp/tmp1234.md", original_filename="pricing.pdf")
        assert exp.is_relevant(hit, case) is True

    def test_keyword_match_all_requires_every_keyword(self):
        case = exp.TestCase(query="q", expected_keywords=["月卡", "顺延"])
        assert exp.is_relevant(_result("c", text="月卡未使用次数说明"), case) is False
        assert exp.is_relevant(_result("c", text="月卡未使用次数可顺延"), case) is True

    def test_keyword_match_any(self):
        case = exp.TestCase(
            query="q", expected_keywords=["月卡", "次卡"], keyword_match="any"
        )
        assert exp.is_relevant(_result("c", text="次卡有效期"), case) is True

    def test_keywords_also_searched_in_title_and_summary(self):
        case = exp.TestCase(query="q", expected_keywords=["加急费"])
        hit = _result("c", text="正文无关", title="价格规则", summary="包含加急费说明")
        assert exp.is_relevant(hit, case) is True

    def test_no_ground_truth_never_matches(self):
        case = exp.TestCase(query="q")
        assert case.has_ground_truth is False
        assert exp.is_relevant(_result("c", text="anything"), case) is False


class TestScoreCase:
    def test_hit_at_rank_three(self):
        case = exp.TestCase(query="q", expected_chunk_ids=["c3"])
        results = [_result("c1"), _result("c2"), _result("c3")]
        out = exp.score_case(case, results, latency_ms=12.0, top_k=10)
        assert out.hit == 1.0
        assert out.first_hit_rank == 3
        assert out.reciprocal_rank == pytest.approx(1 / 3)
        assert out.precision == pytest.approx(1 / 3)

    def test_miss_scores_zero(self):
        case = exp.TestCase(query="q", expected_chunk_ids=["zzz"])
        out = exp.score_case(case, [_result("c1")], latency_ms=1.0, top_k=10)
        assert out.hit == 0.0
        assert out.first_hit_rank is None
        assert out.reciprocal_rank == 0.0

    def test_top_k_cutoff_excludes_later_hits(self):
        case = exp.TestCase(query="q", expected_chunk_ids=["c3"])
        results = [_result("c1"), _result("c2"), _result("c3")]
        out = exp.score_case(case, results, latency_ms=1.0, top_k=2)
        assert out.hit == 0.0
        assert out.n_returned == 2

    def test_empty_results(self):
        case = exp.TestCase(query="q", expected_chunk_ids=["c1"])
        out = exp.score_case(case, [], latency_ms=1.0, top_k=10)
        assert out.hit == 0.0
        assert out.precision == 0.0
        assert out.n_returned == 0


class TestAggregate:
    def test_averages_and_percentiles(self):
        case_hit = exp.TestCase(query="q", expected_chunk_ids=["c1"])
        hit = exp.score_case(case_hit, [_result("c1")], latency_ms=10.0, top_k=10)
        miss = exp.score_case(case_hit, [_result("zz")], latency_ms=30.0, top_k=10)
        agg = exp.aggregate([hit, miss])
        assert agg["hit_rate"] == pytest.approx(0.5)
        assert agg["mrr"] == pytest.approx(0.5)
        assert agg["latency_p50_ms"] == pytest.approx(20.0)
        assert agg["avg_first_hit_rank"] == pytest.approx(1.0)

    def test_empty_input(self):
        assert exp.aggregate([]) == {}


class TestVariantSettings:
    @pytest.mark.parametrize(
        "variant,dense,sparse,rerank",
        [
            ("dense", True, False, False),
            ("sparse", False, True, False),
            ("hybrid", True, True, False),
            ("hybrid_rerank", True, True, True),
        ],
    )
    def test_toggles(self, variant, dense, sparse, rerank):
        derived = exp.variant_settings(_settings(), variant)
        assert derived.retrieval.enable_dense is dense
        assert derived.retrieval.enable_sparse is sparse
        assert derived.rerank.enabled is rerank

    def test_unknown_variant_raises(self):
        with pytest.raises(ValueError):
            exp.variant_settings(_settings(), "nope")

    def test_base_settings_untouched(self):
        base = _settings()
        exp.variant_settings(base, "sparse")
        assert base.retrieval.enable_dense is True


class TestLoadTestCases:
    def test_skips_cases_without_ground_truth(self, tmp_path):
        payload = {
            "test_cases": [
                {"query": "kept", "expected_keywords": ["x"]},
                {"query": "dropped", "expected_chunk_ids": [], "expected_sources": []},
            ]
        }
        path = tmp_path / "golden.json"
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        cases = exp.load_test_cases(path)
        assert [c.query for c in cases] == ["kept"]

    def test_all_cases_without_ground_truth_raises(self, tmp_path):
        path = tmp_path / "golden.json"
        path.write_text(json.dumps({"test_cases": [{"query": "q"}]}), encoding="utf-8")
        with pytest.raises(ValueError, match="ground truth"):
            exp.load_test_cases(path)

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            exp.load_test_cases(tmp_path / "nope.json")

    def test_shipped_golden_set_is_valid(self):
        path = _REPO_ROOT / "tests" / "fixtures" / "golden_test_set.json"
        cases = exp.load_test_cases(path)
        assert len(cases) == 5
        assert all(c.has_ground_truth for c in cases)


class TestCachingEmbedding:
    def test_embeds_each_text_once(self):
        class Fake:
            def __init__(self):
                self.seen = []

            def embed(self, texts, trace=None, **kwargs):
                self.seen.extend(texts)
                return [[float(len(t))] for t in texts]

        inner = Fake()
        client = exp.CachingEmbedding(inner)
        assert client.embed(["a", "bb"]) == [[1.0], [2.0]]
        assert client.embed(["a", "bb"]) == [[1.0], [2.0]]
        assert inner.seen == ["a", "bb"]
        assert client.calls == 1


class TestRetrievalSettingsToggles:
    def test_defaults_to_hybrid(self):
        s = RetrievalSettings(dense_top_k=1, sparse_top_k=1, fusion_top_k=1, rrf_k=60)
        assert s.enable_dense is True
        assert s.enable_sparse is True

    def test_parsed_from_yaml_mapping(self):
        from src.core.settings import Settings as SettingsModel

        data = {
            "llm": {"provider": "openai", "model": "m", "temperature": 0.0, "max_tokens": 8},
            "embedding": {"provider": "openai", "model": "e", "dimensions": 8},
            "vector_store": {
                "provider": "chroma",
                "persist_directory": "./x",
                "collection_name": "default",
            },
            "retrieval": {
                "dense_top_k": 20,
                "sparse_top_k": 20,
                "fusion_top_k": 10,
                "rrf_k": 60,
                "enable_sparse": False,
            },
            "rerank": {"enabled": False, "provider": "llm", "model": "r", "top_k": 5},
            "evaluation": {"enabled": False, "provider": "custom", "metrics": ["mrr"]},
            "observability": {
                "log_level": "INFO",
                "trace_enabled": False,
                "trace_file": "./t.jsonl",
                "structured_logging": False,
            },
        }
        settings = SettingsModel.from_dict(data)
        assert settings.retrieval.enable_dense is True
        assert settings.retrieval.enable_sparse is False

    def test_hybrid_search_config_reads_toggles(self):
        from src.core.query_engine.hybrid_search import HybridSearch

        settings = _settings(
            retrieval=RetrievalSettings(
                dense_top_k=5,
                sparse_top_k=6,
                fusion_top_k=7,
                rrf_k=60,
                enable_sparse=False,
            )
        )
        config = HybridSearch(settings=settings).config
        assert config.enable_dense is True
        assert config.enable_sparse is False
        assert config.dense_top_k == 5
