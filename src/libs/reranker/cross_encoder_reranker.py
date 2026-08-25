"""Cross-Encoder 重排实现：直接对 (query, passage) 对打分。

需额外安装 sentence-transformers；打分失败时抛出 CrossEncoderRerankError，
由上层回退到 RRF 融合顺序。
"""

from __future__ import annotations

import logging
from typing import Any

from src.libs.reranker.base_reranker import BaseReranker

logger = logging.getLogger(__name__)


class CrossEncoderRerankError(RuntimeError):
    """Cross-Encoder 重排失败。"""


class CrossEncoderReranker(BaseReranker):
    """基于 Cross-Encoder 模型的重排器。

    相比 bi-encoder 精度更高但算力开销更大；model 参数可注入 mock 便于测试。
    """

    def __init__(
        self,
        settings: Any,
        model: Any | None = None,
        timeout: float = 10.0,
        **kwargs: Any
    ) -> None:
        """初始化。

        Args:
            settings: 应用配置，需包含 rerank 段。
            model: 预初始化的 CrossEncoder；为 None 时按 settings.rerank.model 加载。
            timeout: 重排最长等待秒数，用于触发上层回退。
            **kwargs: provider 专属参数。
        """
        self.settings = settings
        self.timeout = timeout
        self.kwargs = kwargs

        if model is not None:
            self.model = model
        else:
            try:
                model_name = self._get_model_name_from_settings(settings)
                self.model = self._load_cross_encoder_model(model_name)
            except Exception as e:
                raise CrossEncoderRerankError(
                    f"Failed to initialize Cross-Encoder model: {e}"
                ) from e

    def _get_model_name_from_settings(self, settings: Any) -> str:
        """从 settings.rerank.model 读取模型名。"""
        try:
            model_name = settings.rerank.model
            if not model_name or not isinstance(model_name, str):
                raise ValueError("Model name must be a non-empty string")
            return model_name
        except AttributeError as e:
            raise AttributeError(
                "Missing configuration: settings.rerank.model. "
                "Please specify 'rerank.model' in settings.yaml"
            ) from e

    def _load_cross_encoder_model(self, model_name: str) -> Any:
        """加载 Cross-Encoder 模型（缺少 sentence-transformers 时抛 ImportError）。"""
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as e:
            raise ImportError(
                "sentence-transformers is required for Cross-Encoder reranking. "
                "Install it with: pip install sentence-transformers"
            ) from e

        try:
            logger.info(f"Loading Cross-Encoder model: {model_name}")
            model = CrossEncoder(model_name)
            logger.info(f"Cross-Encoder model loaded successfully: {model_name}")
            return model
        except Exception as e:
            raise RuntimeError(
                f"Failed to load Cross-Encoder model '{model_name}': {e}"
            ) from e

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        trace: Any | None = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """按 Cross-Encoder 分数重排。

        Args:
            query: 用户查询。
            candidates: 候选记录，需含 text 或 content 字段用于打分。
            trace: 可选 TraceContext。
            **kwargs: 额外参数，如 top_k。

        Returns:
            按分数降序的候选列表，每项附加 rerank_score 字段。
        """
        self.validate_query(query)
        self.validate_candidates(candidates)

        top_k = kwargs.get("top_k", len(candidates))
        if not isinstance(top_k, int) or top_k < 1:
            raise ValueError(f"top_k must be a positive integer, got {top_k}")

        try:
            pairs = self._prepare_pairs(query, candidates)
            scores = self._score_pairs(pairs, trace=trace)
            reranked = self._attach_scores_and_sort(candidates, scores, top_k)

            if trace:
                self._log_trace(trace, query, len(candidates), len(reranked))

            return reranked

        except Exception as e:
            logger.error(f"Cross-Encoder reranking failed: {e}", exc_info=True)
            # 抛出而非静默降级：上层据此回退到 RRF 融合顺序。
            raise CrossEncoderRerankError(
                f"Cross-Encoder reranking failed: {e}"
            ) from e

    def _prepare_pairs(
        self,
        query: str,
        candidates: list[dict[str, Any]]
    ) -> list[tuple[str, str]]:
        """构造 (query, passage) 对，text 与 content 两种键都兼容。"""
        pairs = []
        for candidate in candidates:
            text = candidate.get("text") or candidate.get("content", "")
            if not isinstance(text, str):
                text = str(text)
            pairs.append((query, text))
        return pairs

    def _score_pairs(
        self,
        pairs: list[tuple[str, str]],
        trace: Any | None = None
    ) -> list[float]:
        """批量打分，返回每对的相关性分数。"""
        try:
            scores = self.model.predict(pairs)

            # sentence-transformers 返回 numpy array，下游按 list 处理。
            if hasattr(scores, 'tolist'):
                scores = scores.tolist()

            return scores

        except Exception as e:
            raise CrossEncoderRerankError(
                f"Failed to score pairs with Cross-Encoder: {e}"
            ) from e

    def _attach_scores_and_sort(
        self,
        candidates: list[dict[str, Any]],
        scores: list[float],
        top_k: int
    ) -> list[dict[str, Any]]:
        """附加 rerank_score 并按降序取前 top_k（拷贝候选，不改原对象）。"""
        scored_candidates = []
        for candidate, score in zip(candidates, scores):
            candidate_copy = candidate.copy()
            candidate_copy["rerank_score"] = float(score)
            scored_candidates.append(candidate_copy)

        sorted_candidates = sorted(
            scored_candidates,
            key=lambda x: x["rerank_score"],
            reverse=True
        )

        return sorted_candidates[:top_k]

    def _log_trace(
        self,
        trace: Any,
        query: str,
        input_count: int,
        output_count: int
    ) -> None:
        """记录重排的输入/输出规模。"""
        logger.debug(
            f"Cross-Encoder rerank: query='{query[:50]}...', "
            f"input={input_count}, output={output_count}"
        )
