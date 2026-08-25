"""Tests for serialised ChromaDB client construction.

Regression guard: concurrent ``chromadb.PersistentClient`` construction leaves
ChromaDB's shared System cache half-initialised, and every racing caller then
fails with "Could not connect to tenant default_tenant".  MCP tool handlers run
concurrently via ``asyncio.to_thread`` and each build their own client, so a
lost race made one tool report "no collections" while a sibling tool answered
from the same store.
"""

from __future__ import annotations

import threading
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.libs.vector_store import chroma_client
from src.libs.vector_store.chroma_client import create_persistent_client


class TestCreatePersistentClient:
    """Construction contract."""

    def test_creates_missing_persist_directory(self, tmp_path: Path) -> None:
        target = tmp_path / "nested" / "chroma"
        client = create_persistent_client(target)
        try:
            assert target.exists()
        finally:
            client.close()

    def test_accepts_str_and_path(self, tmp_path: Path) -> None:
        for target in (str(tmp_path / "as_str"), tmp_path / "as_path"):
            client = create_persistent_client(target)
            client.close()

    def test_returns_a_usable_client(self, tmp_path: Path) -> None:
        client = create_persistent_client(tmp_path / "usable")
        try:
            client.get_or_create_collection(name="test_collection")
            assert any(
                c.name == "test_collection" for c in client.list_collections()
            )
        finally:
            client.close()

    def test_construction_failure_is_wrapped(self, tmp_path: Path) -> None:
        with patch("chromadb.PersistentClient", side_effect=OSError("disk gone")):
            with pytest.raises(RuntimeError, match="Failed to initialize ChromaDB client"):
                create_persistent_client(tmp_path / "boom")

    def test_lock_is_released_after_failure(self, tmp_path: Path) -> None:
        """A raising constructor must not leave the module lock held."""
        with patch("chromadb.PersistentClient", side_effect=OSError("disk gone")):
            with pytest.raises(RuntimeError):
                create_persistent_client(tmp_path / "boom")

        assert not chroma_client._CONSTRUCTION_LOCK.locked()
        client = create_persistent_client(tmp_path / "after_failure")
        client.close()


class TestConstructionIsSerialised:
    """The lock must actually serialise overlapping constructions."""

    def test_constructor_calls_never_overlap(self, tmp_path: Path) -> None:
        overlaps = []
        active = []
        active_lock = threading.Lock()

        def slow_constructor(*args, **kwargs):
            with active_lock:
                active.append(1)
                if len(active) > 1:
                    overlaps.append(len(active))
            # Long enough that unsynchronised threads would certainly overlap.
            threading.Event().wait(0.02)
            with active_lock:
                active.pop()
            return MagicMock()

        with patch("chromadb.PersistentClient", side_effect=slow_constructor):
            threads = [
                threading.Thread(
                    target=lambda: create_persistent_client(tmp_path / "shared")
                )
                for _ in range(6)
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

        assert overlaps == []

    def test_concurrent_cold_start_all_succeed(self, tmp_path: Path) -> None:
        """End-to-end: 6 threads against a cold directory, no failures.

        This is the exact shape that failed before serialisation.
        """
        errors: list[str] = []
        clients: list = []
        clients_lock = threading.Lock()

        def build() -> None:
            try:
                client = create_persistent_client(tmp_path / "cold")
                with clients_lock:
                    clients.append(client)
            except Exception as exc:  # pragma: no cover - the regression itself
                errors.append(f"{type(exc).__name__}: {exc}")

        threads = [threading.Thread(target=build) for _ in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        try:
            assert errors == []
            assert len(clients) == 6
        finally:
            for client in clients:
                try:
                    client.close()
                except Exception:
                    pass


class TestMissingDependency:
    """A clear message when chromadb is absent."""

    def test_import_error_is_actionable(self, tmp_path: Path, monkeypatch) -> None:
        import builtins

        real_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name == "chromadb" or name.startswith("chromadb."):
                raise ImportError("No module named 'chromadb'")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", fake_import)

        with pytest.raises(ImportError, match="pip install chromadb"):
            create_persistent_client(tmp_path / "no_chromadb")
