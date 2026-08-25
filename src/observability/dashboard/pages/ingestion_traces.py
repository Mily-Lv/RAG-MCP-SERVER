"""摄取追踪页：浏览 ingestion trace，按 load / split / transform / embed / upsert 逐阶段展开详情。"""

from __future__ import annotations

import logging
from typing import Any

import streamlit as st

from src.observability.dashboard.services.trace_service import TraceService

logger = logging.getLogger(__name__)


def render() -> None:
    """Render the Ingestion Traces page."""
    st.header("🔬 摄取追踪")

    svc = TraceService()
    traces = svc.list_traces(trace_type="ingestion")

    if not traces:
        st.info("暂无摄取追踪记录。请先运行一次摄取操作！")
        return

    st.subheader(f"📋 追踪历史 ({len(traces)})")

    for idx, trace in enumerate(traces):
        trace_id = trace.get("trace_id", "unknown")
        started = trace.get("started_at", "—")
        total_ms = trace.get("elapsed_ms")
        total_label = f"{total_ms:.0f} ms" if total_ms is not None else "—"
        meta = trace.get("metadata", {})
        source_path = meta.get("source_path", "—")

        file_name = source_path.rsplit("/", 1)[-1].rsplit("\\", 1)[-1] if source_path != "—" else "—"
        status = trace.get("status", "success")
        status_color = "green" if status == "success" else "red"
        status_label = "✅ success" if status == "success" else "❌ failed"
        expander_title = f"📄 **{file_name}** · {total_label} · {started[:19]} · :{status_color}[{status_label}]"

        with st.expander(expander_title, expanded=(idx == 0)):
            # trace_id 是本页与 logs/traces.jsonl 关联的主键，必须展示出来
            st.caption(f"trace_id: `{trace_id}`  ·  源文件: `{source_path}`")
            timings = svc.get_stage_timings(trace)
            stages_by_name = {t["stage_name"]: t for t in timings}

            # 1. 概览指标
            st.markdown("#### 📊 管道概览")
            st.caption(f"来源: `{source_path}`")

            load_d = stages_by_name.get("load", {}).get("data", {})
            split_d = stages_by_name.get("split", {}).get("data", {})
            transform_d = stages_by_name.get("transform", {}).get("data", {})
            embed_d = stages_by_name.get("embed", {}).get("data", {})
            upsert_d = stages_by_name.get("upsert", {}).get("data", {})

            c1, c2, c3, c4, c5 = st.columns(5)
            with c1:
                st.metric("文档长度", f"{load_d.get('text_length', 0):,} 字符")
            with c2:
                st.metric("分块数", split_d.get("chunk_count", 0))
            with c3:
                st.metric("图片数", load_d.get("image_count", 0))
            with c4:
                st.metric("向量数", upsert_d.get("vector_count", 0))
            with c5:
                st.metric("总耗时", total_label)

            st.divider()

            # 2. 阶段耗时瀑布图（只取主流程阶段，不含子阶段）
            main_stages = [
                t for t in timings
                if t["stage_name"] in ("load", "split", "transform", "embed", "upsert")
            ]
            if main_stages:
                st.markdown("#### ⏱️ 阶段耗时")
                chart_data = {t["stage_name"]: t["elapsed_ms"] for t in main_stages}
                st.bar_chart(chart_data, horizontal=True)
                st.table([
                    {
                        "阶段": t["stage_name"],
                        "耗时 (ms)": round(t["elapsed_ms"], 2),
                    }
                    for t in main_stages
                ])

            # 诊断提示
            _render_ingestion_diagnostics(stages_by_name, load_d, split_d, transform_d, embed_d, upsert_d)

            st.divider()

            # 3. 各阶段详情
            st.markdown("#### 🔍 阶段详情")

            tab_defs = []
            if "load" in stages_by_name:
                tab_defs.append(("📄 加载", "load"))
            if "split" in stages_by_name:
                tab_defs.append(("✂️ 分块", "split"))
            if "transform" in stages_by_name:
                tab_defs.append(("🔄 转换", "transform"))
            if "embed" in stages_by_name:
                tab_defs.append(("🔢 编码", "embed"))
            if "upsert" in stages_by_name:
                tab_defs.append(("💾 写入", "upsert"))

            if tab_defs:
                tabs = st.tabs([label for label, _ in tab_defs])
                for tab, (label, key) in zip(tabs, tab_defs):
                    with tab:
                        stage = stages_by_name[key]
                        data = stage.get("data", {})
                        elapsed = stage.get("elapsed_ms")
                        if elapsed is not None:
                            st.caption(f"⏱️ {elapsed:.1f} ms")

                        if key == "load":
                            _render_load_stage(data, trace_idx=idx)
                        elif key == "split":
                            _render_split_stage(data, trace_idx=idx)
                        elif key == "transform":
                            _render_transform_stage(data, trace_idx=idx)
                        elif key == "embed":
                            _render_embed_stage(data)
                        elif key == "upsert":
                            _render_upsert_stage(data)
            else:
                st.info("暂无阶段详情。")


def _render_ingestion_diagnostics(
    stages_by_name: dict[str, Any],
    load_d: dict[str, Any],
    split_d: dict[str, Any],
    transform_d: dict[str, Any],
    embed_d: dict[str, Any],
    upsert_d: dict[str, Any],
) -> None:
    """Render diagnostic hints for ingestion pipeline stages."""
    expected = ["load", "split", "transform", "embed", "upsert"]
    present = [s for s in expected if s in stages_by_name]
    missing = [s for s in expected if s not in stages_by_name]

    if missing:
        missing_labels = {"load": "📄 加载", "split": "✂️ 分块", "transform": "🔄 转换", "embed": "🔢 编码", "upsert": "💾 写入"}
        names = ", ".join(missing_labels.get(m, m) for m in missing)
        if "load" in missing:
            st.error(
                f"**管道不完整 — 缺少阶段: {names}。** "
                "加载阶段失败或被跳过。文档可能已损坏或格式不受支持。"
            )
        else:
            st.warning(
                f"**管道不完整 — 缺少阶段: {names}。** "
                "处理过程中可能发生了错误。请查看日志获取详细信息。"
            )

    # 各阶段专属诊断
    if "load" in stages_by_name and load_d.get("text_length", 0) == 0:
        st.warning("**加载阶段产生了空文本。** 文档可能仅包含图片或格式不受支持。")

    if "split" in stages_by_name and split_d.get("chunk_count", 0) == 0:
        st.warning("**分块阶段产生了 0 个分块。** 文档文本可能过短或为空。")

    if "transform" in stages_by_name:
        refined_llm = transform_d.get("refined_by_llm", 0)
        refined_rule = transform_d.get("refined_by_rule", 0)
        if refined_llm == 0 and refined_rule == 0:
            st.info("**转换:** 没有分块被精炼。LLM 精炼可能已禁用或对短分块跳过。")

    if "embed" in stages_by_name and embed_d.get("dense_vector_count", 0) == 0:
        st.warning("**编码阶段产生了 0 个向量。** 嵌入 API 可能失败了。请检查 API 密钥和端点。")

    if "upsert" in stages_by_name:
        vec_count = upsert_d.get("vector_count", upsert_d.get("dense_store", {}).get("count", 0))
        if vec_count == 0:
            st.warning("**写入阶段存储了 0 个向量。** 数据库写入可能失败。")

    # 任何阶段携带 error 字段都要暴露
    for stage_name in present:
        stage_data = stages_by_name[stage_name].get("data", {})
        err = stage_data.get("error", "")
        if err:
            label = stage_name.replace("_", " ").title()
            st.error(f"**{label} 阶段错误:** {err}")


# 各阶段详情渲染器

def _render_load_stage(data: dict[str, Any], *, trace_idx: int = 0) -> None:
    """Render Load stage: raw document preview."""
    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("文档 ID", data.get("doc_id", "—")[:16])
    with c2:
        st.metric("文本长度", f"{data.get('text_length', 0):,}")
    with c3:
        st.metric("图片数", data.get("image_count", 0))

    preview = data.get("text_preview", "")
    if preview:
        st.markdown("**原始文档文本**")
        st.text_area(
            "raw_text",
            value=preview,
            height=max(120, min(len(preview) // 2, 600)),
            disabled=True,
            label_visibility="collapsed",
            key=f"load_raw_text_{trace_idx}",
        )
    else:
        st.info("此追踪中未记录文本预览。")


def _render_split_stage(data: dict[str, Any], *, trace_idx: int = 0) -> None:
    """Render Split stage: chunk list with texts."""
    c1, c2 = st.columns(2)
    with c1:
        st.metric("分块数", data.get("chunk_count", 0))
    with c2:
        st.metric("平均大小", f"{data.get('avg_chunk_size', 0)} 字符")

    chunks = data.get("chunks", [])
    if chunks:
        st.markdown("**分块后的结果**")
        for i, chunk in enumerate(chunks):
            char_len = chunk.get("char_len", 0)
            chunk_id = chunk.get("chunk_id", "")
            text = chunk.get("text", "")
            header = f"📝 **分块 #{i+1}** — `{chunk_id[:20]}` — {char_len} 字符"
            with st.expander(header, expanded=(i < 2)):
                st.text_area(
                    f"split_{i}",
                    value=text,
                    height=max(100, min(len(text) // 2, 500)),
                    disabled=True,
                    label_visibility="collapsed",
                    key=f"split_{trace_idx}_{i}",
                )
    else:
        st.info("未记录分块文本。请重新运行摄取以生成新的追踪。")


def _render_transform_stage(data: dict[str, Any], *, trace_idx: int = 0) -> None:
    """渲染 transform 阶段：精练前后对比与增强元数据。"""
    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric(
            "LLM/规则精炼",
            f"{data.get('refined_by_llm', 0)} / {data.get('refined_by_rule', 0)}",
        )
    with c2:
        st.metric(
            "LLM/规则增强",
            f"{data.get('enriched_by_llm', 0)} / {data.get('enriched_by_rule', 0)}",
        )
    with c3:
        st.metric("图片描述", data.get("captioned_chunks", 0))

    chunks = data.get("chunks", [])
    if chunks:
        st.markdown("**逐块转换结果**")
        for i, chunk in enumerate(chunks):
            chunk_id = chunk.get("chunk_id", "")
            refined_by = chunk.get("refined_by", "")
            enriched_by = chunk.get("enriched_by", "")
            title = chunk.get("title", "")
            tags = chunk.get("tags", [])
            summary = chunk.get("summary", "")
            text_before = chunk.get("text_before", "")
            text_after = chunk.get("text_after", "")

            badge_parts = []
            if refined_by:
                badge_parts.append(f"精炼:`{refined_by}`")
            if enriched_by:
                badge_parts.append(f"增强:`{enriched_by}`")
            badges = " · ".join(badge_parts)

            header = f"🔄 **分块 #{i+1}** — `{chunk_id[:20]}` — {badges}"
            with st.expander(header, expanded=(i == 0)):
                if title or tags or summary:
                    st.markdown("**增强元数据**")
                    meta_cols = st.columns(3)
                    with meta_cols[0]:
                        st.markdown(f"**标题:** {title}" if title else "_无标题_")
                    with meta_cols[1]:
                        if tags:
                            st.markdown("**标签:** " + ", ".join(f"`{t}`" for t in tags))
                        else:
                            st.markdown("_无标签_")
                    with meta_cols[2]:
                        if summary:
                            st.markdown(f"**摘要:** {summary}")

                if text_before or text_after:
                    st.markdown("**文本对比**")
                    # 两侧用同一高度，否则对比时上下对不齐
                    _max_len = max(len(text_before or ""), len(text_after or ""))
                    _h = max(150, min(_max_len // 2, 600))
                    col_before, col_after = st.columns(2)
                    with col_before:
                        st.markdown("*精炼前:*")
                        st.text_area(
                            f"before_{i}",
                            value=text_before if text_before else "(空)",
                            height=_h,
                            disabled=True,
                            label_visibility="collapsed",
                            key=f"transform_before_{trace_idx}_{i}",
                        )
                    with col_after:
                        st.markdown("*精炼 + 增强后:*")
                        st.text_area(
                            f"after_{i}",
                            value=text_after if text_after else "(空)",
                            height=_h,
                            disabled=True,
                            label_visibility="collapsed",
                            key=f"transform_after_{trace_idx}_{i}",
                        )
    else:
        st.info("未记录逐块转换数据。请重新运行摄取以生成新的追踪。")


def _render_embed_stage(data: dict[str, Any]) -> None:
    """Render Embed stage: dual-path Dense + Sparse encoding details."""
    # 概览指标
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("稠密向量数", data.get("dense_vector_count", 0))
    with c2:
        st.metric("维度", data.get("dense_dimension", 0))
    with c3:
        st.metric("稀疏文档数", data.get("sparse_doc_count", 0))
    with c4:
        st.metric("方法", data.get("method", "—"))

    chunks = data.get("chunks", [])
    if not chunks:
        st.info("未记录分块编码数据。")
        return

    # 双路逐 chunk 明细
    st.markdown("---")
    dense_tab, sparse_tab = st.tabs(["🟦 稠密编码", "🟨 稀疏编码 (BM25)"])

    with dense_tab:
        st.markdown("每个分块 → 通过嵌入模型生成**浮点向量**（如 `text-embedding-ada-002`）")
        dense_rows = []
        for i, chunk in enumerate(chunks):
            char_len = chunk.get("char_len", 0)
            dense_rows.append({
                "#": i + 1,
                "分块 ID": chunk.get("chunk_id", ""),
                "字符数": char_len,
                "预估 Token": max(1, char_len // 3),
                "稠密维度": chunk.get("dense_dim", data.get("dense_dimension", "—")),
            })
        st.table(dense_rows)

    with sparse_tab:
        st.markdown("每个分块 → 用于 BM25 索引的**词频统计**")
        sparse_rows = []
        for i, chunk in enumerate(chunks):
            sparse_rows.append({
                "#": i + 1,
                "分块 ID": chunk.get("chunk_id", ""),
                "文档长度 (词)": chunk.get("doc_length", "—"),
                "唯一词数": chunk.get("unique_terms", "—"),
            })
        st.table(sparse_rows)

        # 逐 chunk 的高权重词
        for i, chunk in enumerate(chunks):
            top_terms = chunk.get("top_terms", [])
            if top_terms:
                with st.expander(f"🔤 分块 {i + 1} — 高频词", expanded=False):
                    term_rows = [{"词": t["term"], "频次": t["freq"]} for t in top_terms]
                    st.table(term_rows)


def _render_upsert_stage(data: dict[str, Any]) -> None:
    """Render Upsert stage: per-store details with chunk mapping."""
    dense_store = data.get("dense_store", {})
    sparse_store = data.get("sparse_store", {})
    image_store = data.get("image_store", {})

    # 概览指标
    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("稠密向量数", dense_store.get("count", data.get("vector_count", 0)))
    with c2:
        st.metric("稀疏 (BM25)", sparse_store.get("count", data.get("bm25_docs", 0)))
    with c3:
        st.metric("图片数", image_store.get("count", data.get("images_indexed", 0)))

    # dense 存储明细
    if dense_store:
        with st.expander("🟦 稠密向量库 (ChromaDB)", expanded=True):
            dc1, dc2 = st.columns(2)
            with dc1:
                st.markdown(f"**后端:** `{dense_store.get('backend', '—')}`")
                st.markdown(f"**集合:** `{dense_store.get('collection', '—')}`")
            with dc2:
                st.markdown(f"**路径:** `{dense_store.get('path', '—')}`")
                st.markdown(f"**向量数:** {dense_store.get('count', 0)}")

    # sparse 存储明细
    if sparse_store:
        with st.expander("🟨 稀疏索引 (BM25)", expanded=True):
            sc1, sc2 = st.columns(2)
            with sc1:
                st.markdown(f"**后端:** `{sparse_store.get('backend', '—')}`")
                st.markdown(f"**集合:** `{sparse_store.get('collection', '—')}`")
            with sc2:
                st.markdown(f"**路径:** `{sparse_store.get('path', '—')}`")
                st.markdown(f"**文档数:** {sparse_store.get('count', 0)}")

    # 图片存储明细
    if image_store and image_store.get("count", 0) > 0:
        with st.expander(f"🖼️ 图片存储 ({image_store.get('count', 0)} 张)", expanded=True):
            st.markdown(f"**后端:** `{image_store.get('backend', '—')}`")
            imgs = image_store.get("images", [])
            if imgs:
                img_rows = [
                    {
                        "图片 ID": img.get("image_id", ""),
                        "页码": img.get("page", 0),
                        "文件": img.get("file_path", ""),
                        "文档哈希": img.get("doc_hash", "")[:16] + "…",
                    }
                    for img in imgs
                ]
                st.table(img_rows)

    # chunk → vector id 映射
    chunk_mapping = data.get("chunk_mapping", [])
    if chunk_mapping:
        with st.expander(f"🔗 分块 → 向量映射 ({len(chunk_mapping)} 条)", expanded=False):
            mapping_rows = [
                {
                    "#": i + 1,
                    "分块 ID": m.get("chunk_id", ""),
                    "向量 ID": m.get("vector_id", ""),
                    "存储": m.get("store", ""),
                    "集合": m.get("collection", ""),
                }
                for i, m in enumerate(chunk_mapping)
            ]
            st.table(mapping_rows)

    # 兼容旧格式：只有 vector_ids
    if not chunk_mapping and not dense_store:
        vector_ids = data.get("vector_ids", [])
        if vector_ids:
            with st.expander("向量 ID", expanded=False):
                for vid in vector_ids:
                    st.code(vid, language=None)
