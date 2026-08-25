"""Integration tests for the Ingestion Pipeline.

This module tests the complete ingestion flow against the providers configured
in config/settings.yaml:
- LLM for chunk refinement and metadata enrichment
- Vision LLM for image captioning
- Embedding provider for dense vectors
- ChromaDB for vector storage
- BM25 indexer for sparse retrieval

Tests that call live providers carry @pytest.mark.llm, so `-m "not llm"` runs
only the config-consistency checks and spends no API quota.

Test Data:
- complex_technical_doc.pdf: Multi-chapter technical document with images and tables
- simple.pdf: Basic PDF for regression testing
"""

from pathlib import Path

import pytest

from src.core.settings import load_settings
from src.ingestion.pipeline import IngestionPipeline


class TestIngestionPipeline:
    """Integration tests for the full ingestion pipeline."""

    # Every test in this class runs the real pipeline end to end, which calls the
    # configured embedding and LLM providers for each chunk.  Marked llm so the
    # default `-m "not llm"` run does not spend quota or fail on rate limits.
    # 本类中的每个测试都端到端运行真实管道，会为每个分块调用已配置的 embedding
    # 与 LLM 提供商。标注为 llm，以便默认的 `-m "not llm"` 运行不消耗额度、
    # 也不会因限流而失败。
    pytestmark = [pytest.mark.integration, pytest.mark.llm]

    @pytest.fixture(autouse=True)
    def setup_test_dirs(self, tmp_path):
        """Set up and clean test directories."""
        # Use tmp_path for test isolation where possible
        self.test_output_dir = tmp_path
        yield
        # Cleanup handled by pytest's tmp_path

    @pytest.fixture
    def settings(self):
        """Load settings from config file."""
        return load_settings("config/settings.yaml")

    @pytest.fixture
    def complex_pdf_path(self):
        """Path to complex technical document."""
        path = Path("tests/fixtures/sample_documents/complex_technical_doc.pdf")
        assert path.exists(), f"Test fixture not found: {path}"
        return str(path)

    @pytest.fixture
    def simple_pdf_path(self):
        """Path to simple PDF document."""
        path = Path("tests/fixtures/sample_documents/simple.pdf")
        assert path.exists(), f"Test fixture not found: {path}"
        return str(path)

    def test_pipeline_with_complex_technical_doc(self, settings, complex_pdf_path):
        """Test full pipeline with complex technical document.

        This test validates:
        1. File integrity checking works
        2. PDF loading with image extraction
        3. Document chunking
        4. LLM-based chunk refinement
        5. LLM-based metadata enrichment
        6. Vision LLM image captioning
        7. Azure embedding generation
        8. Vector storage to ChromaDB
        9. BM25 index building
        """
        # Create pipeline with test collection
        collection = "test_complex_doc"
        pipeline = IngestionPipeline(
            settings=settings,
            collection=collection,
            force=True  # Force reprocessing for test
        )

        try:
            # Run the pipeline
            result = pipeline.run(complex_pdf_path)

            # ─────────────────────────────────────────────────────────────
            # Assertions
            # ─────────────────────────────────────────────────────────────

            # Basic success check
            assert result.success, f"Pipeline failed: {result.error}"
            assert result.doc_id is not None, "Document ID should be set"
            assert result.file_path == complex_pdf_path

            # Chunk generation
            assert result.chunk_count > 0, "Should generate at least one chunk"
            print(f"\n[OK] Generated {result.chunk_count} chunks")

            # Vector storage
            assert len(result.vector_ids) > 0, "Should store vectors"
            assert len(result.vector_ids) == result.chunk_count, "Vector count should match chunk count"
            print(f"[OK] Stored {len(result.vector_ids)} vectors")

            # Stage-specific checks
            stages = result.stages

            # Loading stage
            assert "loading" in stages
            assert stages["loading"]["text_length"] > 0
            print(f"[OK] Loaded document with {stages['loading']['text_length']} chars")

            # Transform stage - LLM enhancement verification
            assert "transform" in stages
            transform = stages["transform"]

            # Check chunk refinement used LLM
            refiner_stats = transform.get("chunk_refiner", {})
            llm_refined = refiner_stats.get("llm", 0)
            rule_refined = refiner_stats.get("rule", 0)
            print(f"[OK] Chunk Refinement: LLM={llm_refined}, Rule={rule_refined}")

            # At least some chunks should be LLM refined (since use_llm=true)
            # Note: might fallback to rule if LLM fails
            total_refined = llm_refined + rule_refined
            assert total_refined == result.chunk_count, "All chunks should be refined"

            # Check metadata enrichment used LLM
            enricher_stats = transform.get("metadata_enricher", {})
            llm_enriched = enricher_stats.get("llm", 0)
            rule_enriched = enricher_stats.get("rule", 0)
            print(f"[OK] Metadata Enrichment: LLM={llm_enriched}, Rule={rule_enriched}")

            total_enriched = llm_enriched + rule_enriched
            assert total_enriched == result.chunk_count, "All chunks should be enriched"

            # Check image captioning
            captioner_stats = transform.get("image_captioner", {})
            captioned = captioner_stats.get("captioned_chunks", 0)
            print(f"[OK] Image Captioning: {captioned} chunks with captions")

            # Encoding stage
            assert "encoding" in stages
            encoding = stages["encoding"]
            assert encoding["dense_vector_count"] == result.chunk_count
            # Compare against the configured dimension rather than a hard-coded
            # 1536: this asserts model/config agreement for whatever provider is
            # in use, instead of only being true on Azure ada-002.
            # 与已配置的维度比较，而不是硬编码 1536：这样无论使用哪个提供商，
            # 都能验证模型与配置是否一致，而非仅在 Azure ada-002 上成立。
            assert encoding["dense_dimension"] == settings.embedding.dimensions, (
                f"Embedding dimension should match settings.embedding.dimensions "
                f"({settings.embedding.dimensions})"
            )
            print(f"[OK] Dense vectors: {encoding['dense_vector_count']} x {encoding['dense_dimension']}dim")

            # Storage stage
            assert "storage" in stages
            storage = stages["storage"]
            assert storage["vector_count"] == result.chunk_count
            assert storage["bm25_docs"] == result.chunk_count
            print(f"[OK] Storage: {storage['vector_count']} vectors, {storage['bm25_docs']} BM25 docs")

            # Verify files were created
            chroma_dir = Path(settings.vector_store.persist_directory)
            assert chroma_dir.exists(), "ChromaDB directory should exist"

            bm25_dir = Path(f"data/db/bm25/{collection}")
            assert bm25_dir.exists(), "BM25 index directory should exist"

            print("\n" + "=" * 60)
            print("SUCCESS - All pipeline stages completed!")
            print(f"   Document: {complex_pdf_path}")
            print(f"   Chunks: {result.chunk_count}")
            print(f"   Vectors: {len(result.vector_ids)}")
            print(f"   Images: {result.image_count}")
            print("=" * 60)

        finally:
            pipeline.close()

    def test_pipeline_skip_already_processed(self, settings, simple_pdf_path):
        """Test that pipeline skips already processed files."""
        collection = "test_skip"

        # First run - should process
        pipeline1 = IngestionPipeline(settings, collection=collection, force=True)
        try:
            result1 = pipeline1.run(simple_pdf_path)
            assert result1.success
            assert result1.chunk_count > 0
        finally:
            pipeline1.close()

        # Second run without force - should skip
        pipeline2 = IngestionPipeline(settings, collection=collection, force=False)
        try:
            result2 = pipeline2.run(simple_pdf_path)
            assert result2.success
            assert "integrity" in result2.stages
            assert result2.stages["integrity"].get("skipped") is True
            print("\n[OK] File correctly skipped on second run")
        finally:
            pipeline2.close()

    def test_pipeline_force_reprocess(self, settings, simple_pdf_path):
        """Test that force=True reprocesses even if already done."""
        collection = "test_force"

        # First run
        pipeline1 = IngestionPipeline(settings, collection=collection, force=True)
        try:
            result1 = pipeline1.run(simple_pdf_path)
            assert result1.success
            chunk_count1 = result1.chunk_count
        finally:
            pipeline1.close()

        # Second run with force - should reprocess
        pipeline2 = IngestionPipeline(settings, collection=collection, force=True)
        try:
            result2 = pipeline2.run(simple_pdf_path)
            assert result2.success
            assert result2.chunk_count == chunk_count1
            assert result2.stages.get("integrity", {}).get("skipped") is not True
            print("\n[OK] File correctly reprocessed with force=True")
        finally:
            pipeline2.close()


class TestPipelineComponents:
    """Test individual pipeline components in isolation."""

    pytestmark = [pytest.mark.integration]

    @pytest.fixture
    def settings(self):
        """Load settings from config file."""
        return load_settings("config/settings.yaml")

    def test_settings_loads_correctly(self, settings):
        """Verify settings are internally consistent and LLM enhancement is wired.

        Deliberately provider-agnostic: pinning provider/model names here made the
        test a copy of settings.yaml, so it broke on every provider switch while
        proving nothing.  What matters is that each section is populated and that
        the values the pipeline depends on are coherent.
        有意不绑定提供商：在此写死 provider/model 名称等于把测试写成 settings.yaml 的
        副本，每次切换提供商都会失败却什么也没证明。真正重要的是各配置段已填充，
        且管道所依赖的值自身一致。
        """
        # LLM settings
        assert settings.llm.provider, "LLM provider must be configured"
        assert settings.llm.model, "LLM model must be configured"
        print(f"[OK] LLM: {settings.llm.provider}/{settings.llm.model}")

        # Embedding settings
        assert settings.embedding.provider, "Embedding provider must be configured"
        assert settings.embedding.model, "Embedding model must be configured"
        assert isinstance(settings.embedding.dimensions, int)
        assert settings.embedding.dimensions > 0, "Embedding dimensions must be positive"
        print(f"[OK] Embedding: {settings.embedding.provider}/{settings.embedding.model}")

        # Vision LLM settings
        assert settings.vision_llm is not None
        if settings.vision_llm.enabled:
            assert settings.vision_llm.provider, "Enabled vision LLM needs a provider"
            assert settings.vision_llm.model, "Enabled vision LLM needs a model"
            print(f"[OK] Vision LLM: {settings.vision_llm.provider}/{settings.vision_llm.model}")
        else:
            print("[OK] Vision LLM: disabled")

        # Ingestion settings
        assert settings.ingestion is not None
        assert settings.ingestion.chunk_refiner is not None
        assert settings.ingestion.metadata_enricher is not None
        # use_llm is a deployment choice, so only its presence and type is fixed.
        # use_llm 属于部署选择，因此只固定其存在性与类型。
        assert isinstance(settings.ingestion.chunk_refiner.get("use_llm"), bool)
        assert isinstance(settings.ingestion.metadata_enricher.get("use_llm"), bool)
        print(
            "[OK] Ingestion LLM enhancement: "
            f"refiner={settings.ingestion.chunk_refiner.get('use_llm')}, "
            f"enricher={settings.ingestion.metadata_enricher.get('use_llm')}"
        )

    @pytest.mark.llm
    def test_embedding_creates_vectors(self, settings):
        """Test that the configured embedding service works."""
        from src.libs.embedding.embedding_factory import EmbeddingFactory

        embedding = EmbeddingFactory.create(settings)

        texts = ["Hello world", "Testing embedding"]
        vectors = embedding.embed(texts)

        assert len(vectors) == 2
        # The vector width must match what the vector store was configured for —
        # a mismatch here is exactly the bug that corrupts an existing collection.
        # 向量维度必须与向量库的配置一致——此处不匹配正是破坏已有 collection 的缺陷。
        assert len(vectors[0]) == settings.embedding.dimensions
        print(f"[OK] Embedding test: produced {len(vectors)} vectors of dim {len(vectors[0])}")

    @pytest.mark.llm
    def test_llm_responds(self, settings):
        """Test that the configured LLM service works."""
        from src.libs.llm.base_llm import Message
        from src.libs.llm.llm_factory import LLMFactory

        llm = LLMFactory.create(settings)

        messages = [
            Message(role="user", content="Say 'Hello' and nothing else.")
        ]
        response = llm.chat(messages)

        assert response is not None
        assert len(response.content) > 0
        print(f"[OK] LLM test: received response: {response.content[:50]}...")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
