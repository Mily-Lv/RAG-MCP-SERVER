"""Metadata enrichment transform: rule-based + optional LLM enhancement."""

import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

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


class MetadataEnricher(BaseTransform):
    """为 chunk 补充 title / summary / tags 元数据。

    由 ingestion.metadata_enricher.use_llm 开关控制（默认关）；LLM 失败时退回
    规则提取结果，并写入 enriched_by 与 enrich_fallback_reason 供观测。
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
        self._prompt_path = prompt_path or str(resolve_path("config/prompts/metadata_enrichment.txt"))

        # ingestion.metadata_enricher 可能是 dataclass 也可能是原始 dict，两种都要兼容
        enricher_config = {}
        if hasattr(settings, 'ingestion') and settings.ingestion is not None:
            ingestion_config = settings.ingestion
            if hasattr(ingestion_config, 'metadata_enricher') and ingestion_config.metadata_enricher:
                enricher_config = ingestion_config.metadata_enricher
            elif isinstance(ingestion_config, dict):
                enricher_config = ingestion_config.get('metadata_enricher', {})

        self.use_llm = enricher_config.get('use_llm', False) if enricher_config else False

    @property
    def llm(self) -> BaseLLM | None:
        """延迟创建 LLM；创建失败则关掉 use_llm 永久转为纯规则模式。"""
        if self.use_llm and self._llm is None:
            try:
                self._llm = LLMFactory.create(self.settings)
                logger.info("LLM initialized for metadata enrichment")
            except Exception as e:
                logger.warning(f"Failed to initialize LLM: {e}. Falling back to rule-based only.")
                self.use_llm = False
        return self._llm

    def transform(
        self,
        chunks: list[Chunk],
        trace: TraceContext | None = None
    ) -> list[Chunk]:
        """为 chunk 列表补全元数据，返回等长结果。"""
        if not chunks:
            return []

        # 只有要调 LLM 时并行才有意义；纯规则提取下线程开销反而更大
        if self.use_llm and self.llm:
            return self._transform_parallel(chunks, trace)
        else:
            return self._transform_sequential(chunks, trace)

    def _enrich_single_chunk(
        self,
        chunk: Chunk,
        trace: TraceContext | None = None
    ) -> tuple[Chunk, str, str | None]:
        """处理单个 chunk，返回 (chunk, enriched_by, 错误信息)。线程安全。"""
        try:
            rule_metadata = self._rule_based_enrich(chunk.text)

            if self.use_llm and self.llm:
                llm_metadata = self._llm_enrich(chunk.text, trace)

                if llm_metadata:
                    enriched_metadata = llm_metadata
                    enriched_by = "llm"
                else:
                    enriched_metadata = rule_metadata
                    enriched_by = "rule"
                    enriched_metadata['enrich_fallback_reason'] = "llm_failed"
            else:
                enriched_metadata = rule_metadata
                enriched_by = "rule"

            final_metadata = {
                **(chunk.metadata or {}),
                **enriched_metadata,
                'enriched_by': enriched_by
            }

            enriched_chunk = Chunk(
                id=chunk.id,
                text=chunk.text,
                metadata=final_metadata,
                source_ref=chunk.source_ref
            )
            return (enriched_chunk, enriched_by, None)

        except Exception as e:
            logger.error(f"Failed to enrich chunk {chunk.id}: {e}")
            text_preview = ""
            if chunk.text:
                text_preview = chunk.text[:100] + '...' if len(chunk.text) > 100 else chunk.text
            minimal_metadata = {
                **(chunk.metadata or {}),
                'title': 'Untitled',
                'summary': text_preview,
                'tags': [],
                'enriched_by': 'error',
                'enrich_error': str(e)
            }
            enriched_chunk = Chunk(
                id=chunk.id,
                text=chunk.text or "",
                metadata=minimal_metadata,
                source_ref=chunk.source_ref
            )
            return (enriched_chunk, "error", str(e))

    def _transform_parallel(
        self,
        chunks: list[Chunk],
        trace: TraceContext | None = None
    ) -> list[Chunk]:
        """用线程池并行处理，结果按下标回填以保持输入顺序。"""
        max_workers = min(DEFAULT_MAX_WORKERS, len(chunks))
        enriched_chunks = [None] * len(chunks)
        llm_enhanced_count = 0
        fallback_count = 0

        logger.debug(f"Processing {len(chunks)} chunks in parallel (max_workers={max_workers})")

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_idx = {
                executor.submit(self._enrich_single_chunk, chunk, trace): idx
                for idx, chunk in enumerate(chunks)
            }

            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                try:
                    enriched_chunk, enriched_by, error = future.result()
                    enriched_chunks[idx] = enriched_chunk

                    if enriched_by == "llm":
                        llm_enhanced_count += 1
                    elif enriched_by == "rule" and error is None:
                        fallback_count += 1
                except Exception as e:
                    logger.error(f"Unexpected error in parallel enrichment: {e}")
                    enriched_chunks[idx] = chunks[idx]

        success_count = sum(1 for c in enriched_chunks if c is not None)

        if trace:
            trace.record_stage("metadata_enricher", {
                "total_chunks": len(chunks),
                "success_count": success_count,
                "llm_enhanced_count": llm_enhanced_count,
                "fallback_count": fallback_count,
                "use_llm": self.use_llm,
                "parallel": True,
                "max_workers": max_workers
            })

        logger.info(
            f"Enriched {success_count}/{len(chunks)} chunks "
            f"(LLM: {llm_enhanced_count}, Fallback: {fallback_count})"
        )

        return enriched_chunks

    def _transform_sequential(
        self,
        chunks: list[Chunk],
        trace: TraceContext | None = None
    ) -> list[Chunk]:
        """逐个处理（LLM 关闭时的路径），单个 chunk 失败时写入最小元数据。"""
        enriched_chunks = []
        success_count = 0
        llm_enhanced_count = 0
        fallback_count = 0

        for chunk in chunks:
            try:
                rule_metadata = self._rule_based_enrich(chunk.text)

                if self.use_llm and self.llm:
                    llm_metadata = self._llm_enrich(chunk.text, trace)

                    if llm_metadata:
                        enriched_metadata = llm_metadata
                        enriched_by = "llm"
                        llm_enhanced_count += 1
                    else:
                        enriched_metadata = rule_metadata
                        enriched_by = "rule"
                        fallback_count += 1
                        enriched_metadata['enrich_fallback_reason'] = "llm_failed"
                else:
                    enriched_metadata = rule_metadata
                    enriched_by = "rule"

                final_metadata = {
                    **(chunk.metadata or {}),
                    **enriched_metadata,
                    'enriched_by': enriched_by
                }

                enriched_chunk = Chunk(
                    id=chunk.id,
                    text=chunk.text,
                    metadata=final_metadata,
                    source_ref=chunk.source_ref
                )
                enriched_chunks.append(enriched_chunk)
                success_count += 1

            except Exception as e:
                # 单个 chunk 失败不丢数据：降级为最小元数据并标记 enriched_by=error
                logger.error(f"Failed to enrich chunk {chunk.id}: {e}")
                text_preview = ""
                if chunk.text:
                    text_preview = chunk.text[:100] + '...' if len(chunk.text) > 100 else chunk.text
                minimal_metadata = {
                    **(chunk.metadata or {}),
                    'title': 'Untitled',
                    'summary': text_preview,
                    'tags': [],
                    'enriched_by': 'error',
                    'enrich_error': str(e)
                }
                enriched_chunk = Chunk(
                    id=chunk.id,
                    text=chunk.text or "",
                    metadata=minimal_metadata,
                    source_ref=chunk.source_ref
                )
                enriched_chunks.append(enriched_chunk)

        if trace:
            trace.record_stage("metadata_enricher", {
                "total_chunks": len(chunks),
                "success_count": success_count,
                "llm_enhanced_count": llm_enhanced_count,
                "fallback_count": fallback_count,
                "use_llm": self.use_llm,
                "parallel": False
            })

        logger.info(
            f"Enriched {success_count}/{len(chunks)} chunks "
            f"(LLM: {llm_enhanced_count}, Fallback: {fallback_count})"
        )

        return enriched_chunks

    def _rule_based_enrich(self, text: str) -> dict[str, Any]:
        """用启发式规则提取 title / summary / tags。"""
        if text is None:
            raise TypeError("Chunk text cannot be None")

        title = self._extract_title(text)

        summary = self._extract_summary(text)

        tags = self._extract_tags(text)

        return {
            'title': title,
            'summary': summary,
            'tags': tags
        }

    def _extract_title(self, text: str) -> str:
        """提取标题，优先级：Markdown 标题 > 较短首行 > 首句 > 首 100 字符。"""
        if not text:
            return "Untitled"

        heading_match = re.match(r'^#{1,6}\s+(.+)$', text, re.MULTILINE)
        if heading_match:
            return heading_match.group(1).strip()

        # 首行以句读点结尾说明它是正文而不是标题
        first_line = text.split('\n')[0].strip()
        if first_line and len(first_line) <= 100 and not first_line.endswith(('.', ',', ';')):
            return first_line

        sentences = re.split(r'[.!?]\s+', text)
        if sentences and sentences[0]:
            title = sentences[0].strip()
            title = re.sub(r'[.!?]+$', '', title)
            if len(title) <= 150:
                return title
            return title[:147] + "..."

        return text[:100].strip() + ("..." if len(text) > 100 else "")

    def _extract_summary(self, text: str, max_sentences: int = 3) -> str:
        """取前 max_sentences 句作摘要，最长 500 字符。"""
        if not text:
            return ""

        sentences = re.split(r'(?<=[.!?])\s+', text)

        summary_sentences = sentences[:max_sentences]
        summary = ' '.join(summary_sentences).strip()

        if len(summary) > 500:
            summary = summary[:497] + "..."

        return summary

    def _extract_tags(self, text: str, max_tags: int = 10) -> list[str]:
        """从专有名词、代码标识符与 Markdown 强调文本中提取关键词。"""
        if not text:
            return []

        tags = set()

        capitalized = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', text)
        tags.update(capitalized[:5])

        identifiers = re.findall(r'\b[a-z]+(?:[A-Z][a-z]*)+\b|\b[a-z]+_[a-z_]+\b', text)
        tags.update(identifiers[:5])

        markdown_keywords = re.findall(r'\*\*(.+?)\*\*|\*(.+?)\*|__(.+?)__|_(.+?)_', text)
        for match in markdown_keywords[:5]:
            for group in match:
                if group:
                    tags.add(group.strip())

        # 排序后截取，保证同一文本每次得到相同 tags
        tag_list = sorted(list(tags))[:max_tags]

        return tag_list

    def _llm_enrich(
        self,
        text: str,
        trace: TraceContext | None = None
    ) -> dict[str, Any] | None:
        """调 LLM 生成元数据，失败返回 None 以便调用方退回规则结果。"""
        if not self.llm:
            return None

        try:
            prompt = self._load_prompt()

            # 只送前 2000 字符：元数据提取不需全文，也避免超出上下文与推高成本
            formatted_prompt = prompt.replace("{chunk_text}", text[:2000])

            messages = [Message(role="user", content=formatted_prompt)]
            response = self.llm.chat(messages)

            if not response:
                logger.warning("LLM returned empty response for metadata enrichment")
                return None

            # 兼容返回裸字符串、ChatResponse.content 与 .text 三种 provider 形态
            response_text = response
            if hasattr(response, 'content'):
                response_text = response.content
            elif hasattr(response, 'text'):
                response_text = response.text
            elif not isinstance(response, str):
                response_text = str(response)

            metadata = self._parse_llm_response(response_text)

            if trace:
                trace.record_stage("llm_enrich", {
                    "success": True,
                    "response_length": len(response_text)
                })

            return metadata

        except Exception as e:
            logger.warning(f"LLM enrichment failed: {e}")
            if trace:
                trace.record_stage("llm_enrich", {
                    "success": False,
                    "error": str(e)
                })
            return None

    def _load_prompt(self) -> str:
        """读取并缓存 prompt 模板，文件缺失时抛 FileNotFoundError。"""
        if self._prompt_template is not None:
            return self._prompt_template

        prompt_path = Path(self._prompt_path)
        if not prompt_path.exists():
            raise FileNotFoundError(f"Prompt file not found: {self._prompt_path}")

        self._prompt_template = prompt_path.read_text(encoding='utf-8')
        logger.info(f"Loaded metadata enrichment prompt from {self._prompt_path}")

        return self._prompt_template

    def _parse_llm_response(self, response: str) -> dict[str, Any]:
        """从 LLM 回复中解析 Title / Summary / Tags 三段。"""
        metadata = {
            'title': '',
            'summary': '',
            'tags': []
        }

        title_match = re.search(r'Title:\s*(.+?)(?:\n|$)', response, re.IGNORECASE)
        if title_match:
            metadata['title'] = title_match.group(1).strip()

        summary_match = re.search(r'Summary:\s*(.+?)(?:\n(?:Tags:|$))', response, re.IGNORECASE | re.DOTALL)
        if summary_match:
            metadata['summary'] = summary_match.group(1).strip()

        tags_match = re.search(r'Tags:\s*(.+?)(?:\n|$)', response, re.IGNORECASE)
        if tags_match:
            tags_text = tags_match.group(1).strip()
            tags = [tag.strip() for tag in tags_text.split(',') if tag.strip()]
            metadata['tags'] = tags

        # 模型未按格式输出时也要保证字段非空
        if not metadata['title']:
            metadata['title'] = 'Untitled'
        if not metadata['summary']:
            metadata['summary'] = response[:500]

        return metadata
