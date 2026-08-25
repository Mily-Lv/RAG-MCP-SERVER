"""Chunk refinement transform: rule-based cleaning + optional LLM enhancement."""

import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from src.core.settings import Settings, resolve_path
from src.core.trace.trace_context import TraceContext
from src.core.types import Chunk
from src.ingestion.transform.base_transform import BaseTransform
from src.libs.llm.base_llm import BaseLLM, Message
from src.libs.llm.llm_factory import LLMFactory
from src.observability.logger import get_logger

logger = get_logger(__name__)

# 并行度取得保守，避免触发 provider 的频率限制
DEFAULT_MAX_WORKERS = 3


class ChunkRefiner(BaseTransform):
    """先规则清洗 chunk 文本，再可选交由 LLM 精修。

    由 ingestion.chunk_refiner.use_llm 开关控制是否调 LLM；LLM 失败时退回规则
    清洗结果而不中断摄取，并将原因记入 metadata。
    """

    def __init__(
        self,
        settings: Settings,
        llm: BaseLLM | None = None,
        prompt_path: str | None = None
    ):
        """初始化，llm 与 prompt_path 主要供测试注入。"""
        self.settings = settings
        self._llm = llm
        self._prompt_template: str | None = None
        self._prompt_path = prompt_path or str(resolve_path("config/prompts/chunk_refinement.txt"))

        self.use_llm = getattr(
            getattr(settings, 'ingestion', None),
            'chunk_refiner',
            {}
        ).get('use_llm', False) if hasattr(settings, 'ingestion') else False

    @property
    def llm(self) -> BaseLLM | None:
        """延迟创建 LLM；创建失败则关掉 use_llm 永久转为纯规则模式。"""
        if self.use_llm and self._llm is None:
            try:
                self._llm = LLMFactory.create(self.settings)
                logger.info("LLM initialized for chunk refinement")
            except Exception as e:
                logger.warning(f"Failed to initialize LLM: {e}. Falling back to rule-based only.")
                self.use_llm = False
        return self._llm

    def transform(
        self,
        chunks: list[Chunk],
        trace: TraceContext | None = None
    ) -> list[Chunk]:
        """精修 chunk 列表，返回等长结果。"""
        if not chunks:
            return []

        # 只有要调 LLM 时并行才有意义；纯规则清洗下线程开销反而更大
        if self.use_llm and self.llm:
            return self._transform_parallel(chunks, trace)
        else:
            return self._transform_sequential(chunks, trace)

    def _refine_single_chunk(
        self,
        chunk: Chunk,
        trace: TraceContext | None = None
    ) -> tuple[Chunk, str, str | None]:
        """精修单个 chunk，返回 (chunk, refined_by, 错误信息)。线程安全。"""
        try:
            rule_refined_text = self._rule_based_refine(chunk.text)

            fallback_reason: str | None = None

            if self.use_llm and self.llm:
                llm_refined_text, fallback_reason = self._llm_refine_with_reason(
                    rule_refined_text, trace
                )

                if llm_refined_text:
                    refined_text = llm_refined_text
                    refined_by = "llm"
                else:
                    refined_text = rule_refined_text
                    refined_by = "rule"
            else:
                refined_text = rule_refined_text
                refined_by = "rule"

            refined_metadata = {
                **(chunk.metadata or {}),
                'refined_by': refined_by,
            }
            # 记下降级原因，否则无法区分“本来就只跑规则”与“LLM 失败退回规则”
            if fallback_reason is not None:
                refined_metadata['refine_fallback_reason'] = fallback_reason

            refined_chunk = Chunk(
                id=chunk.id,
                text=refined_text,
                metadata=refined_metadata,
                source_ref=chunk.source_ref
            )
            return (refined_chunk, refined_by, None)

        except Exception as e:
            logger.error(f"Failed to refine chunk {chunk.id}: {e}")
            return (chunk, "error", str(e))

    def _transform_parallel(
        self,
        chunks: list[Chunk],
        trace: TraceContext | None = None
    ) -> list[Chunk]:
        """用线程池并行精修，结果按下标回填以保持输入顺序。"""
        max_workers = min(DEFAULT_MAX_WORKERS, len(chunks))
        refined_chunks = [None] * len(chunks)
        llm_enhanced_count = 0
        fallback_count = 0

        logger.debug(f"Processing {len(chunks)} chunks in parallel (max_workers={max_workers})")

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_idx = {
                executor.submit(self._refine_single_chunk, chunk, trace): idx
                for idx, chunk in enumerate(chunks)
            }

            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                try:
                    refined_chunk, refined_by, error = future.result()
                    refined_chunks[idx] = refined_chunk

                    if refined_by == "llm":
                        llm_enhanced_count += 1
                    elif refined_by == "rule" and error is None:
                        fallback_count += 1
                except Exception as e:
                    logger.error(f"Unexpected error in parallel refinement: {e}")
                    refined_chunks[idx] = chunks[idx]

        success_count = sum(1 for c in refined_chunks if c is not None)

        if trace:
            trace.record_stage("chunk_refiner", {
                "total_chunks": len(chunks),
                "success_count": success_count,
                "llm_enhanced_count": llm_enhanced_count,
                "fallback_count": fallback_count,
                "use_llm": self.use_llm,
                "parallel": True,
                "max_workers": max_workers
            })

        logger.info(
            f"Refined {success_count}/{len(chunks)} chunks "
            f"(LLM: {llm_enhanced_count}, fallback: {fallback_count})"
        )

        return refined_chunks

    def _transform_sequential(
        self,
        chunks: list[Chunk],
        trace: TraceContext | None = None
    ) -> list[Chunk]:
        """逐个精修（LLM 关闭时的路径），单个 chunk 失败只保留原 chunk。"""
        refined_chunks = []
        success_count = 0
        llm_enhanced_count = 0
        fallback_count = 0

        for chunk in chunks:
            try:
                rule_refined_text = self._rule_based_refine(chunk.text)

                fallback_reason: str | None = None

                if self.use_llm and self.llm:
                    llm_refined_text, fallback_reason = self._llm_refine_with_reason(
                        rule_refined_text, trace
                    )

                    if llm_refined_text:
                        refined_text = llm_refined_text
                        refined_by = "llm"
                        llm_enhanced_count += 1
                    else:
                        refined_text = rule_refined_text
                        refined_by = "rule"
                        fallback_count += 1
                else:
                    refined_text = rule_refined_text
                    refined_by = "rule"

                refined_metadata = {
                    **(chunk.metadata or {}),
                    'refined_by': refined_by,
                }
                # 与并行路径一致；写入新 chunk 的 metadata，不修改调用方传入的对象
                if fallback_reason is not None:
                    refined_metadata['refine_fallback_reason'] = fallback_reason

                refined_chunk = Chunk(
                    id=chunk.id,
                    text=refined_text,
                    metadata=refined_metadata,
                    source_ref=chunk.source_ref
                )
                refined_chunks.append(refined_chunk)
                success_count += 1

            except Exception as e:
                logger.error(f"Failed to refine chunk {chunk.id}: {e}")
                refined_chunks.append(chunk)

        if trace:
            trace.record_stage("chunk_refiner", {
                "total_chunks": len(chunks),
                "success_count": success_count,
                "llm_enhanced_count": llm_enhanced_count,
                "fallback_count": fallback_count,
                "use_llm": self.use_llm,
                "parallel": False
            })

        logger.info(
            f"Refined {success_count}/{len(chunks)} chunks "
            f"(LLM: {llm_enhanced_count}, fallback: {fallback_count})"
        )

        return refined_chunks

    def _rule_based_refine(self, text: str) -> str:
        """规则清洗：去页眉页脚与分隔线、HTML 注释与标签，并归一化空白。

        代码块先抽出占位、清洗完再回填，避免其内部格式被误伤。
        """
        if not text:
            return text

        if not text.strip():
            return ""

        code_blocks = []
        code_block_pattern = r'```[\s\S]*?```'

        def extract_code_block(match):
            code_blocks.append(match.group(0))
            return f"__CODE_BLOCK_{len(code_blocks)-1}__"

        text = re.sub(code_block_pattern, extract_code_block, text)

        # 先整段删除带页眉页脚字样的分隔线区块，再清掉剩下的裸分隔线
        text = re.sub(
            r'─{10,}.*?(?:Page \d+|Footer|Section \d+|©|Confidential).*?─{10,}',
            '',
            text,
            flags=re.IGNORECASE | re.DOTALL
        )
        text = re.sub(r'─{10,}', '', text)

        text = re.sub(r'<!--.*?-->', '', text, flags=re.DOTALL)

        # 去掉标签但保留其中文字
        text = re.sub(r'<[^>]+>', '', text)

        text = re.sub(r' {2,}', ' ', text)

        # 压到两个换行而不是一个，保留段落分隔
        text = re.sub(r'\n{3,}', '\n\n', text)

        lines = text.split('\n')
        lines = [line.rstrip() for line in lines]
        text = '\n'.join(lines)

        for i, code_block in enumerate(code_blocks):
            text = text.replace(f"__CODE_BLOCK_{i}__", code_block)

        text = text.strip()

        return text

    def _llm_refine(
        self,
        text: str,
        trace: TraceContext | None = None
    ) -> str | None:
        """LLM 精修，失败返回 None（不关心原因的简化入口）。"""
        refined_text, _reason = self._llm_refine_with_reason(text, trace)
        return refined_text

    def _llm_refine_with_reason(
        self,
        text: str,
        trace: TraceContext | None = None
    ) -> tuple[str | None, str | None]:
        """执行 LLM 精修，并返回 (结果, 降级原因)。

        成功时原因为 None；失败时结果为 None、原因为如 "llm_error: ..." 的短标记，
        由调用方写入 chunk metadata 供观测。
        """
        if not text or not text.strip():
            return text, None

        try:
            prompt_template = self._load_prompt()
            if not prompt_template:
                logger.warning("Prompt template not found, skipping LLM refinement")
                return None, "prompt_not_found"

            if '{text}' not in prompt_template:
                logger.error("Prompt template missing {text} placeholder")
                return None, "prompt_missing_placeholder"

            prompt = prompt_template.replace('{text}', text)

            messages = [Message(role="user", content=prompt)]
            response = self.llm.chat(messages, trace=trace)

            # 兼容返回裸字符串的 provider 与返回 ChatResponse 的 provider
            if isinstance(response, str):
                refined_text = response
            else:
                refined_text = response.content

            if refined_text and refined_text.strip():
                return refined_text.strip(), None
            else:
                logger.warning("LLM returned empty result")
                return None, "llm_empty_response"

        except Exception as e:
            logger.warning(f"LLM refinement failed: {e}")
            return None, f"llm_error: {e}"

    def _load_prompt(self) -> str | None:
        """读取并缓存 prompt 模板，文件缺失返回 None。"""
        if self._prompt_template is not None:
            return self._prompt_template

        try:
            prompt_path = Path(self._prompt_path)
            if not prompt_path.exists():
                logger.warning(f"Prompt file not found: {self._prompt_path}")
                return None

            self._prompt_template = prompt_path.read_text(encoding='utf-8')
            logger.debug(f"Loaded prompt template from {self._prompt_path}")
            return self._prompt_template

        except Exception as e:
            logger.error(f"Failed to load prompt template: {e}")
            return None
