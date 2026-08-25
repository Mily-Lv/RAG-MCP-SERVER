"""Tests for settings loading and validation."""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from src.core.settings import SettingsError, load_settings


def _write_yaml(path: Path, content: str) -> None:
    path.write_text(textwrap.dedent(content).strip() + "\n", encoding="utf-8")


def test_load_settings_success(tmp_path: Path) -> None:
    config = """
    llm:
      provider: openai
      model: gpt-4o-mini
      temperature: 0.0
      max_tokens: 1024
    embedding:
      provider: openai
      model: text-embedding-3-small
      dimensions: 1536
    vector_store:
      provider: chroma
      persist_directory: ./data/db/chroma
      collection_name: knowledge_hub
    retrieval:
      dense_top_k: 20
      sparse_top_k: 20
      fusion_top_k: 10
      rrf_k: 60
    rerank:
      enabled: false
      provider: none
      model: cross-encoder/ms-marco-MiniLM-L-6-v2
      top_k: 5
    evaluation:
      enabled: false
      provider: custom
      metrics:
        - hit_rate
        - mrr
    observability:
      log_level: INFO
      trace_enabled: true
      trace_file: ./logs/traces.jsonl
      structured_logging: true
    ingestion:
      chunk_size: 1000
      chunk_overlap: 200
      splitter: recursive
      batch_size: 100
    """
    settings_path = tmp_path / "settings.yaml"
    _write_yaml(settings_path, config)

    settings = load_settings(settings_path)

    assert settings.llm.provider == "openai"
    assert settings.embedding.dimensions == 1536
    assert settings.vector_store.collection_name == "knowledge_hub"
    assert settings.retrieval.rrf_k == 60
    assert settings.rerank.provider == "none"
    assert settings.evaluation.metrics == ["hit_rate", "mrr"]
    assert settings.observability.log_level == "INFO"
    assert settings.ingestion is not None


def test_missing_required_field_raises_error(tmp_path: Path) -> None:
    config = """
    llm:
      provider: openai
      model: gpt-4o-mini
      temperature: 0.0
      max_tokens: 1024
    embedding:
      model: text-embedding-3-small
      dimensions: 1536
    vector_store:
      provider: chroma
      persist_directory: ./data/db/chroma
      collection_name: knowledge_hub
    retrieval:
      dense_top_k: 20
      sparse_top_k: 20
      fusion_top_k: 10
      rrf_k: 60
    rerank:
      enabled: false
      provider: none
      model: cross-encoder/ms-marco-MiniLM-L-6-v2
      top_k: 5
    evaluation:
      enabled: false
      provider: custom
      metrics:
        - hit_rate
    observability:
      log_level: INFO
      trace_enabled: true
      trace_file: ./logs/traces.jsonl
      structured_logging: true
    """
    settings_path = tmp_path / "settings.yaml"
    _write_yaml(settings_path, config)

    with pytest.raises(SettingsError, match="embedding.provider"):
        load_settings(settings_path)

_MINIMAL_CONFIG = """
llm:
  provider: openai
  model: gpt-4o-mini
  temperature: 0.0
  max_tokens: 1024
embedding:
  provider: openai
  model: text-embedding-3-small
  dimensions: 1536
vector_store:
  provider: chroma
  persist_directory: ./data/db/chroma
  collection_name: knowledge_hub
retrieval:
  dense_top_k: 20
  sparse_top_k: 20
  fusion_top_k: 10
  rrf_k: 60
rerank:
  enabled: false
  provider: none
  model: cross-encoder/ms-marco-MiniLM-L-6-v2
  top_k: 5
{evaluation}
observability:
  log_level: INFO
  trace_enabled: true
  trace_file: ./logs/traces.jsonl
  structured_logging: true
ingestion:
  chunk_size: 1000
  chunk_overlap: 200
  splitter: recursive
  batch_size: 100
"""


def _load_with_evaluation(tmp_path: Path, evaluation_block: str):
    """Load settings from the minimal config with a custom evaluation section."""
    settings_path = tmp_path / "settings.yaml"
    _write_yaml(
        settings_path,
        _MINIMAL_CONFIG.format(evaluation=textwrap.dedent(evaluation_block).strip()),
    )
    return load_settings(settings_path)


def test_evaluation_backends_defaults_to_empty(tmp_path: Path) -> None:
    """`backends` is optional — single-backend providers omit it."""
    settings = _load_with_evaluation(
        tmp_path,
        """
        evaluation:
          enabled: true
          provider: custom
          metrics:
            - hit_rate
        """,
    )
    assert settings.evaluation.backends == []


def test_evaluation_backends_is_parsed(tmp_path: Path) -> None:
    """Composite provider needs `backends` to reach CompositeEvaluator."""
    settings = _load_with_evaluation(
        tmp_path,
        """
        evaluation:
          enabled: true
          provider: composite
          backends:
            - custom
            - ragas
          metrics:
            - hit_rate
            - faithfulness
        """,
    )
    assert settings.evaluation.backends == ["custom", "ragas"]


def test_evaluation_backends_rejects_non_list(tmp_path: Path) -> None:
    with pytest.raises(SettingsError, match="evaluation.backends"):
        _load_with_evaluation(
            tmp_path,
            """
            evaluation:
              enabled: true
              provider: composite
              backends: custom
              metrics:
                - hit_rate
            """,
        )
