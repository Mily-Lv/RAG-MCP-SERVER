"""LLM 重排实现：用 config/prompts/rerank.txt 让 LLM 给候选打分。

LLM 调用或输出解析失败时抛出 LLMRerankError，由上层回退到 RRF 融合顺序。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.core.settings import resolve_path
from src.libs.llm.base_llm import BaseLLM, Message
from src.libs.llm.llm_factory import LLMFactory
from src.libs.reranker.base_reranker import BaseReranker


class LLMRerankError(RuntimeError):
    """LLM 重排失败。"""


class LLMReranker(BaseReranker):
    """基于 LLM 打分的重排器，要求 LLM 返回结构化 JSON 数组。"""

    def __init__(
        self,
        settings: Any,
        prompt_path: str | None = None,
        llm: BaseLLM | None = None,
        **kwargs: Any
    ) -> None:
        """初始化。

        Args:
            settings: 应用配置，需包含 llm 与 rerank 段。
            prompt_path: 提示词文件路径，默认 config/prompts/rerank.txt。
            llm: 预置 LLM 实例；为 None 时经 LLMFactory 创建（测试可注入 mock）。
            **kwargs: provider 专属参数。
        """
        self.settings = settings
        self.prompt_path = prompt_path or str(resolve_path("config/prompts/rerank.txt"))
        self.llm = llm or LLMFactory.create(settings)
        self.kwargs = kwargs

        try:
            self.prompt_template = self._load_prompt_template(self.prompt_path)
        except Exception as e:
            raise LLMRerankError(f"Failed to load rerank prompt from {self.prompt_path}: {e}") from e

    def _load_prompt_template(self, path: str) -> str:
        """读取重排提示词模板。"""
        prompt_file = Path(path)
        if not prompt_file.exists():
            raise FileNotFoundError(f"Rerank prompt file not found: {path}")

        return prompt_file.read_text(encoding="utf-8")

    def _build_rerank_prompt(self, query: str, candidates: list[dict[str, Any]]) -> str:
        """把 query 与候选拼进提示词模板。"""
        candidates_text = []
        for i, candidate in enumerate(candidates):
            passage_id = candidate.get("id", f"passage_{i}")
            text = candidate.get("text", candidate.get("content", ""))
            candidates_text.append(f"Passage ID: {passage_id}\nText: {text}\n")

        candidates_str = "\n".join(candidates_text)

        full_prompt = f"{self.prompt_template}\n\nQuery: {query}\n\nPassages:\n{candidates_str}\n\nOutput your response as a JSON array of objects, one per passage."

        return full_prompt

    def _parse_llm_response(self, response_text: str) -> list[dict[str, Any]]:
        """解析并校验 LLM 输出，要求每项含 passage_id 与数值 score。"""
        text = response_text.strip()

        # LLM 常把 JSON 包在 markdown 代码块里，先剥掉围栏再解析。
        if text.startswith("```json"):
            text = text[7:]
        elif text.startswith("```"):
            text = text[3:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()

        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as e:
            raise LLMRerankError(
                f"LLM response is not valid JSON: {e}\nResponse: {response_text[:200]}"
            ) from e

        if not isinstance(parsed, list):
            raise LLMRerankError(
                f"Expected JSON array, got {type(parsed).__name__}\nResponse: {response_text[:200]}"
            )

        for i, item in enumerate(parsed):
            if not isinstance(item, dict):
                raise LLMRerankError(
                    f"Item {i} is not a dict (type: {type(item).__name__})"
                )
            if "passage_id" not in item:
                raise LLMRerankError(f"Item {i} missing required field 'passage_id'")
            if "score" not in item:
                raise LLMRerankError(f"Item {i} missing required field 'score'")

            score = item["score"]
            if not isinstance(score, (int, float)):
                raise LLMRerankError(
                    f"Item {i} score must be numeric, got {type(score).__name__}: {score}"
                )

        return parsed

    def _map_results_to_candidates(
        self,
        parsed_results: list[dict[str, Any]],
        candidates: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """按 passage_id 把 LLM 打分映射回原候选对象，并按分数降序排列。"""
        id_to_candidate = {}
        for i, candidate in enumerate(candidates):
            candidate_id = candidate.get("id", f"passage_{i}")
            id_to_candidate[candidate_id] = candidate

        reranked = []
        for result in parsed_results:
            passage_id = result["passage_id"]
            score = result["score"]

            if passage_id in id_to_candidate:
                candidate = id_to_candidate[passage_id].copy()
                candidate["rerank_score"] = float(score)
                reranked.append(candidate)

        reranked.sort(key=lambda x: x.get("rerank_score", 0), reverse=True)

        return reranked

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        trace: Any | None = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """调用 LLM 打分并重排。

        Args:
            query: 用户查询。
            candidates: 候选记录。
            trace: 可选 TraceContext。
            **kwargs: 透传给 LLM 的参数（timeout、temperature 等）。

        Returns:
            按 LLM 分数降序的候选列表，每项附加 rerank_score。
        """
        self.validate_query(query)
        self.validate_candidates(candidates)

        # 单个候选无需重排，省掉一次 LLM 调用。
        if len(candidates) == 1:
            return candidates

        try:
            prompt = self._build_rerank_prompt(query, candidates)
        except Exception as e:
            raise LLMRerankError(f"Failed to build rerank prompt: {e}") from e

        try:
            messages = [Message(role="user", content=prompt)]
            response = self.llm.chat(messages, trace=trace, **kwargs)
            response_text = response.content
        except Exception as e:
            # 统一抛 LLMRerankError，由上层决定是否回退到融合顺序。
            raise LLMRerankError(f"LLM call failed during reranking: {e}") from e

        try:
            parsed_results = self._parse_llm_response(response_text)
        except LLMRerankError:
            raise
        except Exception as e:
            raise LLMRerankError(f"Failed to parse LLM rerank response: {e}") from e

        try:
            reranked = self._map_results_to_candidates(parsed_results, candidates)
        except Exception as e:
            raise LLMRerankError(f"Failed to map LLM results to candidates: {e}") from e

        return reranked
