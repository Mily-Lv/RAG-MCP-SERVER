"""摄取流水线：integrity → load → split → transform → embed → upsert 六阶段编排。

SHA256 指纹命中即跳过（force=True 强制重建），LLM 相关阶段失败降级不中断链路。
"""

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from src.core.settings import Settings, load_settings, resolve_path
from src.core.trace.trace_context import TraceContext

# Ingestion layer imports
from src.ingestion.chunking.document_chunker import DocumentChunker
from src.ingestion.embedding.batch_processor import BatchProcessor
from src.ingestion.embedding.dense_encoder import DenseEncoder
from src.ingestion.embedding.sparse_encoder import SparseEncoder
from src.ingestion.storage.bm25_indexer import BM25Indexer
from src.ingestion.storage.image_storage import ImageStorage
from src.ingestion.storage.vector_upserter import VectorUpserter
from src.ingestion.transform.chunk_refiner import ChunkRefiner
from src.ingestion.transform.image_captioner import ImageCaptioner
from src.ingestion.transform.metadata_enricher import MetadataEnricher
from src.libs.embedding.embedding_factory import EmbeddingFactory

# Libs layer imports
from src.libs.loader.file_integrity import SQLiteIntegrityChecker
from src.libs.loader.loader_factory import LoaderFactory
from src.observability.logger import get_logger

logger = get_logger(__name__)


class PipelineResult:
    """流水线执行结果，doc_id 为文件内容 SHA256，stages 按阶段名记录各自统计。"""

    def __init__(
        self,
        success: bool,
        file_path: str,
        doc_id: str | None = None,
        chunk_count: int = 0,
        image_count: int = 0,
        vector_ids: list[str] | None = None,
        error: str | None = None,
        stages: dict[str, Any] | None = None
    ):
        self.success = success
        self.file_path = file_path
        self.doc_id = doc_id
        self.chunk_count = chunk_count
        self.image_count = image_count
        self.vector_ids = vector_ids or []
        self.error = error
        self.stages = stages or {}

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典（vector_ids 只保留数量）。"""
        return {
            "success": self.success,
            "file_path": self.file_path,
            "doc_id": self.doc_id,
            "chunk_count": self.chunk_count,
            "image_count": self.image_count,
            "vector_ids_count": len(self.vector_ids),
            "error": self.error,
            "stages": self.stages
        }


class IngestionPipeline:
    """文档摄取流水线，构造时按 settings 装配六个阶段所需的全部组件。"""

    def __init__(
        self,
        settings: Settings,
        collection: str = "default",
        force: bool = False
    ):
        """装配所有阶段组件。

        Args:
            settings: 应用配置
            collection: 文档归属的 collection
            force: 为 True 时忽略摄取历史强制重建
        """
        self.settings = settings
        self.collection = collection
        self.force = force

        # 报错时要能指出是哪个 provider/模型失败的
        self._llm_provider = getattr(settings.llm, 'provider', 'unknown')
        self._llm_model = getattr(settings.llm, 'model', 'unknown')
        self._embedding_provider = getattr(settings.embedding, 'provider', 'unknown')
        self._embedding_model = getattr(settings.embedding, 'model', 'unknown')

        logger.info("Initializing Ingestion Pipeline components...")

        self.integrity_checker = SQLiteIntegrityChecker(db_path=str(resolve_path("data/db/ingestion_history.db")))
        logger.info("  ✓ FileIntegrityChecker initialized")

        # PyMuPDF 缺失时 PDF 图片会被静默丢弃，所以提前探测并显式告警
        try:
            import fitz  # noqa: F401 — only checking availability
            self._pymupdf_available = True
        except ImportError:
            self._pymupdf_available = False

        self._image_storage_dir = str(resolve_path(f"data/images/{collection}"))
        if self._pymupdf_available:
            logger.info("  ✓ LoaderFactory initialized (PDF image extraction enabled)")
        else:
            logger.error(
                "PyMuPDF (fitz) is not installed — PDF image extraction is NOT available. "
                "Install with: pip install pymupdf"
            )
            logger.warning("  ⚠️  LoaderFactory initialized WITHOUT PDF image extraction")

        self.chunker = DocumentChunker(settings)
        logger.info("  ✓ DocumentChunker initialized")

        self.chunk_refiner = ChunkRefiner(settings)
        logger.info(f"  ✓ ChunkRefiner initialized (use_llm={self.chunk_refiner.use_llm})")

        self.metadata_enricher = MetadataEnricher(settings)
        logger.info(f"  ✓ MetadataEnricher initialized (use_llm={self.metadata_enricher.use_llm})")

        self.image_captioner = ImageCaptioner(settings)
        has_vision = self.image_captioner.llm is not None
        logger.info(f"  ✓ ImageCaptioner initialized (vision_enabled={has_vision})")

        embedding = EmbeddingFactory.create(settings)
        batch_size = settings.ingestion.batch_size if settings.ingestion else 100
        self.dense_encoder = DenseEncoder(embedding, batch_size=batch_size)
        logger.info(f"  ✓ DenseEncoder initialized (provider={settings.embedding.provider})")

        self.sparse_encoder = SparseEncoder()
        logger.info("  ✓ SparseEncoder initialized")

        self.batch_processor = BatchProcessor(
            dense_encoder=self.dense_encoder,
            sparse_encoder=self.sparse_encoder,
            batch_size=batch_size
        )
        logger.info(f"  ✓ BatchProcessor initialized (batch_size={batch_size})")

        self.vector_upserter = VectorUpserter(settings, collection_name=collection)
        logger.info(f"  ✓ VectorUpserter initialized (provider={settings.vector_store.provider}, collection={collection})")

        self.bm25_indexer = BM25Indexer(index_dir=str(resolve_path(f"data/db/bm25/{collection}")))
        logger.info("  ✓ BM25Indexer initialized")

        self.image_storage = ImageStorage(
            db_path=str(resolve_path("data/db/image_index.db")),
            images_root=str(resolve_path("data/images"))
        )
        logger.info("  ✓ ImageStorage initialized")

        logger.info("Pipeline initialization complete!")

    def run(
        self,
        file_path: str,
        trace: TraceContext | None = None,
        on_progress: Callable[[str, int, int], None] | None = None,
    ) -> PipelineResult:
        """对单个文件执行完整摄取流程。

        Args:
            file_path: 待处理文件路径
            trace: 可选的 TraceContext
            on_progress: 阶段完成回调 (stage_name, current, total)，current 为
                1-based 阶段序号，total 固定为 6

        Returns:
            PipelineResult
        """
        file_path = Path(file_path)
        stages: dict[str, Any] = {}
        _total_stages = 6

        def _notify(stage_name: str, step: int) -> None:
            if on_progress is not None:
                on_progress(stage_name, step, _total_stages)

        logger.info("=" * 60)
        logger.info(f"Starting Ingestion Pipeline for: {file_path}")
        logger.info(f"Collection: {self.collection}")
        logger.info("=" * 60)

        try:
            # Stage 1: 指纹校验
            logger.info("\n📋 Stage 1: File Integrity Check")
            _notify("integrity", 1)

            file_hash = self.integrity_checker.compute_sha256(str(file_path))
            logger.info(f"  File hash: {file_hash[:16]}...")

            if not self.force and self.integrity_checker.should_skip(file_hash):
                logger.info("  ⏭️  File already processed, skipping (use force=True to reprocess)")
                return PipelineResult(
                    success=True,
                    file_path=str(file_path),
                    doc_id=file_hash,
                    stages={"integrity": {"skipped": True, "reason": "already_processed"}}
                )

            stages["integrity"] = {"file_hash": file_hash, "skipped": False}
            logger.info("  ✓ File needs processing")

            # Stage 2: 加载
            logger.info("\n📄 Stage 2: Document Loading")
            _notify("load", 2)

            _t0 = time.monotonic()
            loader = getattr(self, "loader", None)
            if loader is None:
                loader = LoaderFactory.create(
                    file_path,
                    extract_images=getattr(self, "_pymupdf_available", False),
                    image_storage_dir=getattr(self, "_image_storage_dir", "data/images"),
                )
            document = loader.load(str(file_path))
            _elapsed = (time.monotonic() - _t0) * 1000.0

            text_preview = document.text[:200].replace('\n', ' ') + "..." if len(document.text) > 200 else document.text
            image_count = len(document.metadata.get("images", []))

            logger.info(f"  Document ID: {document.id}")
            logger.info(f"  Text length: {len(document.text)} chars")
            logger.info(f"  Images extracted: {image_count}")
            logger.info(f"  Preview: {text_preview[:100]}...")

            stages["loading"] = {
                "doc_id": document.id,
                "text_length": len(document.text),
                "image_count": image_count
            }
            if trace is not None:
                trace.record_stage("load", {
                    "method": loader.__class__.__name__,
                    "doc_type": document.metadata.get("doc_type", ""),
                    "doc_id": document.id,
                    "text_length": len(document.text),
                    "image_count": image_count,
                    "text_preview": document.text,
                }, elapsed_ms=_elapsed)

            # Stage 3: 切分
            logger.info("\n✂️  Stage 3: Document Chunking")
            _notify("split", 3)

            _t0 = time.monotonic()
            chunks = self.chunker.split_document(document)
            _elapsed = (time.monotonic() - _t0) * 1000.0

            logger.info(f"  Chunks generated: {len(chunks)}")
            if chunks:
                logger.info(f"  First chunk ID: {chunks[0].id}")
                logger.info(f"  First chunk preview: {chunks[0].text[:100]}...")

            stages["chunking"] = {
                "chunk_count": len(chunks),
                "avg_chunk_size": sum(len(c.text) for c in chunks) // len(chunks) if chunks else 0
            }
            if trace is not None:
                trace.record_stage("split", {
                    "method": "recursive",
                    "chunk_count": len(chunks),
                    "avg_chunk_size": sum(len(c.text) for c in chunks) // len(chunks) if chunks else 0,
                    "chunks": [
                        {
                            "chunk_id": c.id,
                            "text": c.text,
                            "char_len": len(c.text),
                            "chunk_index": c.metadata.get("chunk_index", i),
                        }
                        for i, c in enumerate(chunks)
                    ],
                }, elapsed_ms=_elapsed)

            # Stage 4: transform（refine → enrich → caption）
            logger.info("\n🔄 Stage 4: Transform Pipeline")
            _notify("transform", 4)

            logger.info("  4a. Chunk Refinement...")
            _t0_transform = time.monotonic()
            # trace 里要展示 refine 前后的文本对比
            _pre_refine_texts = {c.id: c.text for c in chunks}
            chunks = self.chunk_refiner.transform(chunks, trace)
            refined_by_llm = sum(1 for c in chunks if c.metadata.get("refined_by") == "llm")
            refined_by_rule = sum(1 for c in chunks if c.metadata.get("refined_by") == "rule")
            logger.info(f"      LLM refined: {refined_by_llm}, Rule refined: {refined_by_rule}")

            logger.info("  4b. Metadata Enrichment...")
            chunks = self.metadata_enricher.transform(chunks, trace)
            enriched_by_llm = sum(1 for c in chunks if c.metadata.get("enriched_by") == "llm")
            enriched_by_rule = sum(1 for c in chunks if c.metadata.get("enriched_by") == "rule")
            logger.info(f"      LLM enriched: {enriched_by_llm}, Rule enriched: {enriched_by_rule}")

            logger.info("  4c. Image Captioning...")
            chunks = self.image_captioner.transform(chunks, trace)
            captioned = sum(1 for c in chunks if c.metadata.get("image_captions"))
            logger.info(f"      Chunks with captions: {captioned}")

            # transform 的 LLM 失败是降级而非中断，这里汇总提示但不抛错
            _llm_errors: list[str] = []
            if trace is not None:
                for entry in trace.stages:
                    stage_name = entry.get("stage", "")
                    data = entry.get("data", {})
                    if data.get("error") and stage_name in ("llm_enrich", "llm_refine", "vision_caption"):
                        _llm_errors.append(data["error"])

            if _llm_errors:
                logger.warning(
                    f"  ⚠️  LLM 调用失败 ({len(_llm_errors)} 次)，"
                    f"提供商: {self._llm_provider}/{self._llm_model}"
                )
                # 只打印第一条错误的详细信息，避免刷屏
                logger.warning(f"      首条错误: {_llm_errors[0]}")  # 只打第一条，避免刷屏
                if len(_llm_errors) > 1:
                    logger.warning(
                        f"      其余 {len(_llm_errors) - 1} 条错误类型相同，"
                        f"请查看 trace 获取完整信息"
                    )

            stages["transform"] = {
                "chunk_refiner": {"llm": refined_by_llm, "rule": refined_by_rule},
                "metadata_enricher": {"llm": enriched_by_llm, "rule": enriched_by_rule},
                "image_captioner": {"captioned_chunks": captioned}
            }
            _elapsed_transform = (time.monotonic() - _t0_transform) * 1000.0
            if trace is not None:
                trace.record_stage("transform", {
                    "method": "refine+enrich+caption",
                    "refined_by_llm": refined_by_llm,
                    "refined_by_rule": refined_by_rule,
                    "enriched_by_llm": enriched_by_llm,
                    "enriched_by_rule": enriched_by_rule,
                    "captioned_chunks": captioned,
                    "chunks": [
                        {
                            "chunk_id": c.id,
                            "text_before": _pre_refine_texts.get(c.id, ""),
                            "text_after": c.text,
                            "char_len": len(c.text),
                            "refined_by": c.metadata.get("refined_by", ""),
                            "enriched_by": c.metadata.get("enriched_by", ""),
                            "title": c.metadata.get("title", ""),
                            "tags": c.metadata.get("tags", []),
                            "summary": c.metadata.get("summary", ""),
                        }
                        for c in chunks
                    ],
                }, elapsed_ms=_elapsed_transform)

            # Stage 5: 编码
            logger.info("\n🔢 Stage 5: Encoding")
            _notify("embed", 5)

            _t0 = time.monotonic()
            batch_result = self.batch_processor.process(chunks, trace)
            _elapsed = (time.monotonic() - _t0) * 1000.0

            dense_vectors = batch_result.dense_vectors
            sparse_stats = batch_result.sparse_stats

            # dense_vectors 为空说明 embedding API 整批失败（限流/鉴权/参数）。
            # 必须在此终止：否则 Storage 阶段会因 chunk_count ≠ vector_count 崩溃。
            if len(dense_vectors) == 0:
                _embed_api_error = ""
                if trace is not None:
                    for entry in trace.stages:
                        stage_name = entry.get("stage", "")
                        data = entry.get("data", {})
                        if stage_name.endswith("_error") and data.get("error"):
                            _embed_api_error = data["error"]
                            break

                error_msg = (
                    f"Encoding stage produced 0 dense vectors for {len(chunks)} chunks. "
                    f"Embedding provider [{self._embedding_provider}/{self._embedding_model}] "
                    f"call failed (rate-limit, auth, or param error). "
                    f"Failed chunks: {batch_result.failed_chunks}/{len(chunks)}"
                )
                if _embed_api_error:
                    error_msg += f" API returned: {_embed_api_error}"
                logger.error(f"  ❌ {error_msg}")

                stages["encoding"] = {
                    "dense_vector_count": 0,
                    "dense_dimension": 0,
                    "sparse_doc_count": len(sparse_stats),
                    "error": error_msg,
                    "failed_chunks": batch_result.failed_chunks,
                }
                if trace is not None:
                    trace.record_stage("embed", {
                        "method": "batch_processor",
                        "dense_vector_count": 0,
                        "dense_dimension": 0,
                        "sparse_doc_count": len(sparse_stats),
                        "error": error_msg,
                        "failed_chunks": batch_result.failed_chunks,
                        "chunks": [
                            {
                                "chunk_id": c.id,
                                "char_len": len(c.text),
                            }
                            for c in chunks
                        ],
                    }, elapsed_ms=_elapsed)

                raise RuntimeError(error_msg)

            logger.info(f"  Dense vectors: {len(dense_vectors)} (dim={len(dense_vectors[0]) if dense_vectors else 0})")
            logger.info(f"  Sparse stats: {len(sparse_stats)} documents")

            stages["encoding"] = {
                "dense_vector_count": len(dense_vectors),
                "dense_dimension": len(dense_vectors[0]) if dense_vectors else 0,
                "sparse_doc_count": len(sparse_stats)
            }
            if trace is not None:
                chunk_details = []
                for idx, c in enumerate(chunks):
                    detail: dict = {
                        "chunk_id": c.id,
                        "char_len": len(c.text),
                    }
                    if idx < len(dense_vectors):
                        detail["dense_dim"] = len(dense_vectors[idx])
                    if idx < len(sparse_stats):
                        ss = sparse_stats[idx]
                        detail["doc_length"] = ss.get("doc_length", 0)
                        detail["unique_terms"] = ss.get("unique_terms", 0)
                        # Top-10 terms by frequency for inspection
                        tf = ss.get("term_frequencies", {})
                        top_terms = sorted(tf.items(), key=lambda x: x[1], reverse=True)[:10]  # 便于人工核查
                        detail["top_terms"] = [{"term": t, "freq": f} for t, f in top_terms]
                    chunk_details.append(detail)

                trace.record_stage("embed", {
                    "method": "batch_processor",
                    "dense_vector_count": len(dense_vectors),
                    "dense_dimension": len(dense_vectors[0]) if dense_vectors else 0,
                    "sparse_doc_count": len(sparse_stats),
                    "chunks": chunk_details,
                }, elapsed_ms=_elapsed)

            # Stage 6: 落库（Chroma + BM25 + 图片索引）
            logger.info("\n💾 Stage 6: Storage")
            _notify("upsert", 6)

            logger.info("  6a. Vector Storage (ChromaDB)...")
            _t0_storage = time.monotonic()
            vector_ids = self.vector_upserter.upsert(chunks, dense_vectors, trace)
            logger.info(f"      Stored {len(vector_ids)} vectors")

            # BM25 的 chunk_id 必须对齐 Chroma 的 vector_id，否则 SparseRetriever
            # 拿到 BM25 命中后无法回向量库取正文
            for stat, vid in zip(sparse_stats, vector_ids):
                stat["chunk_id"] = vid

            # 必须传 doc_hash（文件内容 SHA256）而不是 chunk_id 前缀：前缀是
            # sha256(source_path)[:8]，用它做 startswith 匹配永远删不掉旧 posting，
            # 重复摄取会留下脏数据。doc_hash 由 remove_by_doc_hash 精确匹配，
            # 与 source_path 变化无关。
            logger.info("  6b. BM25 Index...")
            self.bm25_indexer.add_documents(
                sparse_stats,
                collection=self.collection,
                doc_hash=document.id,
                trace=trace,
            )
            logger.info(f"      Index built for {len(sparse_stats)} documents")

            # 图片文件已由 PdfLoader 落盘，这里只建索引；非 PDF 走到这里是空操作
            logger.info("  6c. Image Storage Index...")
            images = document.metadata.get("images", [])
            for img in images:
                img_path = Path(img["path"])
                if img_path.exists():
                    self.image_storage.register_image(
                        image_id=img["id"],
                        file_path=img_path,
                        collection=self.collection,
                        doc_hash=file_hash,
                        page_num=img.get("page", 0)
                    )
            logger.info(f"      Indexed {len(images)} images")

            stages["storage"] = {
                "vector_count": len(vector_ids),
                "bm25_docs": len(sparse_stats),
                "images_indexed": len(images)
            }
            _elapsed_storage = (time.monotonic() - _t0_storage) * 1000.0
            if trace is not None:
                chunk_storage = [
                    {
                        "chunk_id": c.id,
                        "vector_id": vector_ids[i] if i < len(vector_ids) else "—",
                        "collection": self.collection,
                        "store": "ChromaDB",
                    }
                    for i, c in enumerate(chunks)
                ]
                image_storage_details = [
                    {
                        "image_id": img["id"],
                        "file_path": str(img["path"]),
                        "page": img.get("page", 0),
                        "doc_hash": file_hash,
                    }
                    for img in images
                ]
                trace.record_stage("upsert", {
                    # 每个 stage 都带 method 供 Dashboard 统一标注；upsert 同时写三个存储
                    "method": "chroma+bm25+images",
                    "dense_store": {
                        "backend": "ChromaDB",
                        "collection": self.collection,
                        "count": len(vector_ids),
                        "path": "data/db/chroma/",
                    },
                    "sparse_store": {
                        "backend": "BM25",
                        "collection": self.collection,
                        "count": len(sparse_stats),
                        "path": f"data/db/bm25/{self.collection}/",
                    },
                    "image_store": {
                        "backend": "ImageStorage (JSON index)",
                        "count": len(images),
                        "images": image_storage_details,
                    },
                    "chunk_mapping": chunk_storage,
                }, elapsed_ms=_elapsed_storage)

            self.integrity_checker.mark_success(file_hash, str(file_path), self.collection)

            logger.info("\n" + "=" * 60)
            logger.info("✅ Pipeline completed successfully!")
            logger.info(f"   Chunks: {len(chunks)}")
            logger.info(f"   Vectors: {len(vector_ids)}")
            logger.info(f"   Images: {len(images)}")
            logger.info("=" * 60)

            return PipelineResult(
                success=True,
                file_path=str(file_path),
                doc_id=file_hash,
                chunk_count=len(chunks),
                image_count=len(images),
                vector_ids=vector_ids,
                stages=stages
            )

        except Exception as e:
            # 各 provider 的异常里已带 provider/模型信息，直接打印原始错误
            logger.error(
                f"❌ Pipeline failed: {e}",
                exc_info=True,
            )
            self.integrity_checker.mark_failed(file_hash, str(file_path), str(e))

            if trace is not None:
                trace.status = "failed"

            return PipelineResult(
                success=False,
                file_path=str(file_path),
                doc_id=file_hash if 'file_hash' in locals() else None,
                error=str(e),
                stages=stages
            )

    def close(self) -> None:
        """释放资源（关闭图片索引连接）。"""
        self.image_storage.close()


def run_pipeline(
    file_path: str,
    settings_path: str | None = None,
    collection: str = "default",
    force: bool = False
) -> PipelineResult:
    """一次性跑完流水线并释放资源的便捷入口。

    Args:
        file_path: 待处理文件路径
        settings_path: settings.yaml 路径，默认 <repo>/config/settings.yaml
        collection: collection 名
        force: 忽略摄取历史强制重建
    """
    settings = load_settings(settings_path)
    pipeline = IngestionPipeline(settings, collection=collection, force=force)

    try:
        return pipeline.run(file_path)
    finally:
        pipeline.close()
