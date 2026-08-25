"""图片描述生成 transform：为 chunk 中引用的图片补上 Vision LLM 描述。

仅处理正文里出现 [IMAGE: id] 占位符的图片，并以缓存避免同一图片重复调用。
"""

import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from src.core.settings import Settings
from src.core.trace.trace_context import TraceContext
from src.core.types import Chunk
from src.ingestion.transform.base_transform import BaseTransform
from src.libs.llm.base_vision_llm import BaseVisionLLM, ImageInput
from src.libs.llm.llm_factory import LLMFactory
from src.observability.logger import get_logger

logger = get_logger(__name__)

IMAGE_PLACEHOLDER_PATTERN = re.compile(r'\[IMAGE:\s*([^\]]+)\]')

# 比文本 LLM 更低：Vision 调用单次耗时与费用都高得多
DEFAULT_MAX_WORKERS = 3


class ImageCaptioner(BaseTransform):
    """用 Vision LLM 为 chunk 中引用的图片生成描述并缝回正文。

    描述结果存于线程安全的缓存，相同图片只调一次 API；Vision LLM 未开启或
    初始化失败时退化为直接返回原 chunk。
    """

    def __init__(
        self,
        settings: Settings,
        llm: BaseVisionLLM | None = None
    ):
        self.settings = settings
        self.llm = None
        self._caption_cache: dict[str, str] = {}
        self._cache_lock = threading.Lock()

        if self.settings.vision_llm and self.settings.vision_llm.enabled:
             try:
                 self.llm = llm or LLMFactory.create_vision_llm(settings)
             except Exception as e:
                 logger.error(f"Failed to initialize Vision LLM: {e}")
                 # 不抛异常：图片描述失败不应阻断整条摄取流水线，此时退化为 no-op
        else:
             logger.warning("Vision LLM is disabled or not configured. ImageCaptioner will skip processing.")

        self.prompt = self._load_prompt()

    def _load_prompt(self) -> str:
        """读取图片描述 prompt，文件缺失时用内置默认值。"""
        from src.core.settings import resolve_path
        prompt_path = resolve_path("config/prompts/image_captioning.txt")
        if prompt_path.exists():
            return prompt_path.read_text(encoding="utf-8").strip()
        return "Describe this image in detail for indexing purposes."

    def _find_referenced_image_ids(self, text: str) -> list[str]:
        """从 [IMAGE: id] 占位符中提取本 chunk 实际引用的图片 ID。"""
        matches = IMAGE_PLACEHOLDER_PATTERN.findall(text)
        return [m.strip() for m in matches]

    def _get_caption(
        self,
        img_id: str,
        img_path: str,
        trace: TraceContext | None = None
    ) -> str | None:
        """取图片描述，命中缓存则不调 API；失败返回 None。线程安全。"""
        with self._cache_lock:
            if img_id in self._caption_cache:
                logger.debug(f"Caption cache hit for image {img_id}")
                return self._caption_cache[img_id]

        if not img_path or not Path(img_path).exists():
            logger.warning(f"Image path not found: {img_path}")
            return None

        try:
            image_input = ImageInput(path=img_path)
            response = self.llm.chat_with_image(
                text=self.prompt,
                image=image_input,
                trace=trace
            )
            caption = response.content

            with self._cache_lock:
                self._caption_cache[img_id] = caption
            logger.debug(f"Generated and cached caption for image {img_id}")

            return caption

        except Exception as e:
            logger.error(f"Failed to caption image {img_path}: {e}")
            return None

    def transform(
        self,
        chunks: list[Chunk],
        trace: TraceContext | None = None
    ) -> list[Chunk]:
        """为 chunk 中引用的图片生成描述并写回正文与元数据。"""
        if not self.llm:
            return chunks

        image_lookup: dict[str, dict] = {}
        for chunk in chunks:
            if chunk.metadata and "images" in chunk.metadata:
                for img_meta in chunk.metadata.get("images", []):
                    img_id = img_meta.get("id")
                    if img_id and img_id not in image_lookup:
                        image_lookup[img_id] = img_meta

        logger.info(f"Found {len(image_lookup)} unique images in document")

        with self._cache_lock:
            self._caption_cache.clear()

        # 先汇总待处理的唯一图片，避免同一图片被多个 chunk 重复提交
        images_to_caption: dict[str, str] = {}
        for chunk in chunks:
            referenced_ids = self._find_referenced_image_ids(chunk.text)
            for img_id in referenced_ids:
                if img_id not in images_to_caption:
                    img_meta = image_lookup.get(img_id)
                    if img_meta and img_meta.get("path"):
                        images_to_caption[img_id] = img_meta.get("path")

        if images_to_caption:
            self._generate_captions_parallel(images_to_caption, trace)

        processed_chunks = []
        total_captions_added = 0

        for chunk in chunks:
            referenced_ids = self._find_referenced_image_ids(chunk.text)

            if not referenced_ids:
                processed_chunks.append(chunk)
                continue

            new_text = chunk.text
            captions = []

            for img_id in referenced_ids:
                img_id_stripped = img_id.strip()

                with self._cache_lock:
                    caption = self._caption_cache.get(img_id_stripped)

                if caption:
                    captions.append({"id": img_id_stripped, "caption": caption})

                    placeholder = f"[IMAGE: {img_id}]"
                    replacement = f"[IMAGE: {img_id}]\n(Description: {caption})"
                    new_text = new_text.replace(placeholder, replacement)
                    total_captions_added += 1

            chunk.text = new_text

            if captions:
                if "image_captions" not in chunk.metadata:
                    chunk.metadata["image_captions"] = []
                chunk.metadata["image_captions"].extend(captions)

            processed_chunks.append(chunk)

        with self._cache_lock:
            api_calls = len(self._caption_cache)
        logger.info(f"Added {total_captions_added} captions, API calls: {api_calls}")

        return processed_chunks

    def _generate_captions_parallel(
        self,
        images_to_caption: dict[str, str],
        trace: TraceContext | None = None
    ) -> None:
        """并行生成多张图片的描述，单张失败只记日志不中断其余。"""
        if not images_to_caption:
            return

        max_workers = min(DEFAULT_MAX_WORKERS, len(images_to_caption))
        logger.debug(f"Generating captions for {len(images_to_caption)} images (max_workers={max_workers})")

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(self._get_caption, img_id, img_path, trace): img_id
                for img_id, img_path in images_to_caption.items()
            }

            for future in as_completed(futures):
                img_id = futures[future]
                try:
                    caption = future.result()
                    if caption:
                        logger.debug(f"Caption generated for {img_id}")
                except Exception as e:
                    logger.error(f"Failed to generate caption for {img_id}: {e}")
