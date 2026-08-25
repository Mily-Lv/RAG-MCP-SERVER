"""fusion 与 rerank 阶段的排名变化追踪，供 trace 与 Dashboard 统一使用。

契约（README 对外承诺，勿改）：rank 为 1-based，rank 1 是得分最高的 chunk；
rank_delta = rank_before - rank_after，正值表示排名上升；新进入的 chunk
没有有意义的差值，上报 None 而非伪造的提升。
"""

from collections.abc import Sequence
from typing import Any

# 哨兵：该 chunk 在阶段输入列表中不存在。
_ABSENT = None


def rank_map(results: Sequence[Any] | None) -> dict[str, int]:
    """把有序结果（最优在前）映射为 chunk_id -> 1-based 排名，重复 id 保留更优位置。"""
    ranks: dict[str, int] = {}
    for position, result in enumerate(results or [], start=1):
        chunk_id = getattr(result, "chunk_id", None)
        if chunk_id is None or chunk_id in ranks:
            continue
        ranks[chunk_id] = position
    return ranks


def annotate_rank_changes(
    chunks: list[dict[str, Any]],
    *,
    before_ranks: dict[str, int],
    source_ranks: dict[str, dict[str, int]] | None = None,
) -> list[dict[str, Any]]:
    """为 trace 快照补充 rank / rank_before / rank_delta，原地修改并返回同一列表。

    参数:
        chunks: 按阶段输出顺序排列的快照字典，每项含 chunk_id。
        before_ranks: 阶段输入列表的排名映射，来自 rank_map。
        source_ranks: 可选的分路排名映射（如 dense / sparse），每条路径额外写入
            ``<route>_rank``，用于显示 chunk 由哪条路召回。
    """
    for position, chunk in enumerate(chunks, start=1):
        chunk_id = chunk.get("chunk_id")
        rank_before = before_ranks.get(chunk_id, _ABSENT)

        chunk["rank"] = position
        chunk["rank_before"] = rank_before
        chunk["rank_delta"] = (
            rank_before - position if rank_before is not None else _ABSENT
        )

        for route, ranks in (source_ranks or {}).items():
            chunk[f"{route}_rank"] = ranks.get(chunk_id, _ABSENT)

    return chunks


def rank_change_summary(
    chunks: Sequence[dict[str, Any]],
    *,
    input_count: int,
) -> dict[str, Any]:
    """汇总一个阶段的排名变动。

    参数:
        chunks: 已由 annotate_rank_changes 标注过的快照。
        input_count: 阶段输入列表大小，用于推导 dropped（未进入输出的候选数）。

    返回:
        moved_up / moved_down / unchanged / new 计数，max_gain / max_drop，以及 dropped。
    """
    deltas = [c.get("rank_delta") for c in chunks]
    known = [d for d in deltas if d is not None]

    return {
        "moved_up": sum(1 for d in known if d > 0),
        "moved_down": sum(1 for d in known if d < 0),
        "unchanged": sum(1 for d in known if d == 0),
        "new": sum(1 for d in deltas if d is None),
        "max_gain": max(known) if known else 0,
        "max_drop": min(known) if known else 0,
        "dropped": max(input_count - len(chunks), 0),
    }
