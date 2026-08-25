"""核心层 rerank：编排 libs.reranker 后端，失败时回退到 RRF fusion 顺序。"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from src.core.query_engine.rank_tracking import (
    annotate_rank_changes,
    rank_change_summary,
    rank_map,
)
from src.core.types import RetrievalResult
from src.libs.reranker.base_reranker import BaseReranker, NoneReranker
from src.libs.reranker.reranker_factory import RerankerFactory

if TYPE_CHECKING:
    from src.core.settings import Settings

logger = logging.getLogger(__name__)


class RerankError(RuntimeError):
    """rerank 失败且未启用回退时抛出。"""


@dataclass
class RerankConfig:
    """CoreReranker 的配置项。"""
    enabled: bool = True
    top_k: int = 5
    timeout: float = 30.0
    fallback_on_error: bool = True


@dataclass
class RerankResult:
    """一次 rerank 的结果，含是否回退与回退原因。"""
    results: list[RetrievalResult] = field(default_factory=list)
    used_fallback: bool = False
    fallback_reason: str | None = None
    reranker_type: str = "none"
    original_order: list[RetrievalResult] | None = None


class CoreReranker:
    """核心层 rerank 编排器，包装 libs.reranker 后端。

    负责 RetrievalResult 与后端 dict 格式的互转；后端失败或超时时按
    fallback_on_error 回退到 RRF fusion 的原始顺序，不让一次失败打断整条链路。
    """

    def __init__(
        self,
        settings: Settings,
        reranker: BaseReranker | None = None,
        config: RerankConfig | None = None,
    ) -> None:
        """初始化。

        参数:
            settings: 含 rerank 配置的应用设置。
            reranker: 可选后端实例，None 时由 RerankerFactory 创建。
            config: 可选 RerankConfig，None 时从 settings 提取。
        """
        self.settings = settings

        if config is not None:
            self.config = config
        else:
            self.config = self._extract_config(settings)

        if reranker is not None:
            self._reranker = reranker
        elif not self.config.enabled:
            self._reranker = NoneReranker(settings=settings)
        else:
            try:
                self._reranker = RerankerFactory.create(settings)
            except Exception as e:
                # 创建后端失败不应阻断查询：退化为不重排
                logger.warning(f"Failed to create reranker, using NoneReranker: {e}")
                self._reranker = NoneReranker(settings=settings)

        self._reranker_type = self._get_reranker_type()

    def _extract_config(self, settings: Settings) -> RerankConfig:
        """从 settings.rerank 提取配置；缺失配置时降级为禁用状态。"""
        try:
            rerank_settings = settings.rerank
            return RerankConfig(
                enabled=bool(rerank_settings.enabled) if rerank_settings else False,
                top_k=int(rerank_settings.top_k) if rerank_settings and hasattr(rerank_settings, 'top_k') else 5,
                timeout=float(getattr(rerank_settings, 'timeout', 30.0)) if rerank_settings else 30.0,
                fallback_on_error=True,
            )
        except AttributeError:
            logger.warning("Missing rerank configuration, using defaults (disabled)")
            return RerankConfig(enabled=False)

    def _get_reranker_type(self) -> str:
        """返回当前后端的类型标识：llm / cross_encoder / none。"""
        class_name = self._reranker.__class__.__name__
        if "LLM" in class_name:
            return "llm"
        elif "CrossEncoder" in class_name:
            return "cross_encoder"
        elif "None" in class_name:
            return "none"
        else:
            return class_name.lower()

    def _results_to_candidates(self, results: list[RetrievalResult]) -> list[dict[str, Any]]:
        """把 RetrievalResult 转成后端要求的候选 dict 格式。"""
        candidates = []
        for result in results:
            candidates.append({
                "id": result.chunk_id,
                "text": result.text,
                "score": result.score,
                "metadata": result.metadata.copy(),
            })
        return candidates

    def _candidates_to_results(
        self,
        candidates: list[dict[str, Any]],
        original_results: list[RetrievalResult],
    ) -> list[RetrievalResult]:
        """把重排后的候选转回 RetrievalResult，并在 metadata 中保留 original_score。"""
        id_to_original = {r.chunk_id: r for r in original_results}

        results = []
        for candidate in candidates:
            chunk_id = candidate["id"]

            if chunk_id in id_to_original:
                original = id_to_original[chunk_id]
                rerank_score = candidate.get("rerank_score", candidate.get("score", 0.0))
                results.append(RetrievalResult(
                    chunk_id=original.chunk_id,
                    score=rerank_score,
                    text=original.text,
                    metadata={
                        **original.metadata,
                        "original_score": original.score,
                        "rerank_score": rerank_score,
                        "reranked": True,
                    },
                ))
            else:
                # 候选不在原始列表中：直接用候选自带数据构建
                results.append(RetrievalResult(
                    chunk_id=chunk_id,
                    score=candidate.get("rerank_score", candidate.get("score", 0.0)),
                    text=candidate.get("text", ""),
                    metadata=candidate.get("metadata", {}),
                ))

        return results

    def rerank(
        self,
        query: str,
        results: list[RetrievalResult],
        top_k: int | None = None,
        trace: Any | None = None,
        **kwargs: Any,
    ) -> RerankResult:
        """用配置的后端对检索结果重排。

        参数:
            query: 用户 query。
            results: 待重排的结果列表。
            top_k: 返回数量，None 时用 config.top_k。
            trace: 可选 TraceContext。
            **kwargs: 透传给后端的额外参数。

        返回:
            RerankResult，包含重排结果、是否回退与后端类型。
        """
        effective_top_k = top_k if top_k is not None else self.config.top_k

        if not results:
            return RerankResult(
                results=[],
                used_fallback=False,
                reranker_type=self._reranker_type,
            )

        if len(results) == 1:
            return RerankResult(
                results=results[:],
                used_fallback=False,
                reranker_type=self._reranker_type,
            )

        # 未启用 rerank 时按原顺序截取 top_k
        if not self.config.enabled or isinstance(self._reranker, NoneReranker):
            return RerankResult(
                results=results[:effective_top_k],
                used_fallback=False,
                reranker_type="none",
                original_order=results[:],
            )

        candidates = self._results_to_candidates(results)

        try:
            logger.debug(f"Reranking {len(candidates)} candidates with {self._reranker_type}")
            _t0 = time.monotonic()
            reranked_candidates = self._reranker.rerank(
                query=query,
                candidates=candidates,
                trace=trace,
                **kwargs,
            )
            _elapsed = (time.monotonic() - _t0) * 1000.0

            reranked_results = self._candidates_to_results(reranked_candidates, results)

            final_results = reranked_results[:effective_top_k]

            logger.info(f"Reranking complete: {len(final_results)} results returned")

            if trace is not None:
                # rank_before 取该 chunk 在交给 reranker 的 fusion 列表中的位置，
                # 因此 rank_delta 精确显示 reranker 提升或打压了谁。
                chunks = annotate_rank_changes(
                    [
                        {
                            "chunk_id": r.chunk_id,
                            "score": round(r.score, 4),
                            "text": r.text or "",
                            "source": r.metadata.get(
                                "source_path", r.metadata.get("source", "")
                            ),
                        }
                        for r in final_results
                    ],
                    before_ranks=rank_map(results),
                )
                trace.record_stage("rerank", {
                    "method": self._reranker_type,
                    "provider": self._reranker_type,
                    "input_count": len(candidates),
                    "output_count": len(final_results),
                    "chunks": chunks,
                    "rank_changes": rank_change_summary(
                        chunks, input_count=len(results)
                    ),
                }, elapsed_ms=_elapsed)

            return RerankResult(
                results=final_results,
                used_fallback=False,
                reranker_type=self._reranker_type,
                original_order=results[:],
            )

        except Exception as e:
            logger.warning(f"Reranking failed, using fallback: {e}")

            if self.config.fallback_on_error:
                # 回退策略：保持 fusion 传入的原始顺序，只截取 top_k，
                # 一次超时不会打断整条检索链路。
                fallback_results = []
                for result in results[:effective_top_k]:
                    fallback_results.append(RetrievalResult(
                        chunk_id=result.chunk_id,
                        score=result.score,
                        text=result.text,
                        metadata={
                            **result.metadata,
                            "reranked": False,
                            "rerank_fallback": True,
                        },
                    ))

                return RerankResult(
                    results=fallback_results,
                    used_fallback=True,
                    fallback_reason=str(e),
                    reranker_type=self._reranker_type,
                    original_order=results[:],
                )
            else:
                raise RerankError(f"Reranking failed and fallback disabled: {e}") from e

    @property
    def reranker_type(self) -> str:
        """当前 rerank 后端类型。"""
        return self._reranker_type

    @property
    def is_enabled(self) -> bool:
        """rerank 是否真正生效（已启用且后端不是 NoneReranker）。"""
        return self.config.enabled and not isinstance(self._reranker, NoneReranker)


def create_core_reranker(
    settings: Settings,
    reranker: BaseReranker | None = None,
) -> CoreReranker:
    """创建 CoreReranker；reranker 非空时覆盖工厂创建的后端。"""
    return CoreReranker(settings=settings, reranker=reranker)
