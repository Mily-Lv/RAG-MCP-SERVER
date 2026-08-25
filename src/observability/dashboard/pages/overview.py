"""总览页：组件配置卡片、collection 统计与 trace 数量。"""

from __future__ import annotations

from typing import Any

import streamlit as st

from src.observability.dashboard.services.config_service import ConfigService


def _safe_collection_stats() -> dict[str, Any]:
    """读取 Chroma 各 collection 的分块数；失败时返回空字典，保证页面仍可渲染。"""
    try:
        from src.core.settings import load_settings, resolve_path
        from src.libs.vector_store.chroma_client import create_persistent_client

        settings = load_settings()
        persist_dir = str(
            resolve_path(settings.vector_store.persist_directory)
        )
        client = create_persistent_client(persist_dir)
        stats: dict[str, Any] = {}
        for col in client.list_collections():
            name = col.name if hasattr(col, "name") else str(col)
            collection = client.get_collection(name)
            stats[name] = {"chunk_count": collection.count()}
        return stats
    except Exception:
        return {}


def render() -> None:
    """渲染总览页。"""
    st.header("📊 系统总览")

    st.subheader("🔧 组件配置")

    try:
        config_service = ConfigService()
        cards = config_service.get_component_cards()
    except Exception as exc:
        st.error(f"加载配置失败: {exc}")
        return

    cols = st.columns(min(len(cards), 3))
    for idx, card in enumerate(cards):
        with cols[idx % len(cols)]:
            st.markdown(f"**{card.name}**")
            st.caption(f"提供商: `{card.provider}`  \n模型: `{card.model}`")
            with st.expander("详细信息"):
                for k, v in card.extra.items():
                    st.text(f"{k}: {v}")

    st.subheader("📁 集合统计")

    stats = _safe_collection_stats()
    if stats:
        stat_cols = st.columns(min(len(stats), 4))
        for idx, (name, info) in enumerate(sorted(stats.items())):
            with stat_cols[idx % len(stat_cols)]:
                count = info.get("chunk_count", "?")
                st.metric(label=name, value=count)
                if count == 0 or count == "?":
                    st.caption("⚠️ 空")
    else:
        st.warning(
            "**未找到集合或 ChromaDB 不可用。** "
            "请前往「摄取管理」页面上传并摄取文档。"
        )

    st.subheader("📈 追踪统计")

    from src.core.settings import resolve_path
    traces_path = resolve_path("logs/traces.jsonl")
    if traces_path.exists():
        line_count = sum(1 for _ in traces_path.open(encoding="utf-8"))
        if line_count > 0:
            st.metric("追踪总数", line_count)
        else:
            st.info("暂无追踪记录。请先运行查询或摄取操作。")
    else:
        st.info("暂无追踪记录。请先运行查询或摄取操作。")
