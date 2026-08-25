#!/usr/bin/env python
"""检索策略 A/B 对照实验脚本。

与 scripts/evaluate.py 的分工：evaluate.py 跑单一配置、会调 LLM 生成答案并做
Ragas 评判；本脚本在同一份 golden test set 上跑多种检索配置并输出对比表，不生成
答案，只有 query embedding 走网络且已缓存，因此念快、便宜、确定。

可选变体：
    dense         仅向量检索
    sparse        仅 BM25 检索
    hybrid        dense + sparse + RRF fusion
    hybrid_rerank hybrid 后再对融合候选 rerank

golden test set 的 ground truth 有三种归属方式，命中任意一种即算相关：
    expected_chunk_ids  精确 chunk id   -> 重新分块后失效
    expected_sources    源文件名       -> 能跨重新分块复用
    expected_keywords   正文关键词     -> 能跨重新分块复用（默认 AND）

chunk_size 一变 chunk id 就变，所以只有关键词 / 源文件类 ground truth 才能支撑
 chunk_size 对比实验。

用法：
    # 在默认 collection 上对比 dense / sparse / hybrid
    python scripts/experiment.py

    # 加上 rerank 变体（会产生 API 调用）
    python scripts/experiment.py --variants dense,sparse,hybrid,hybrid_rerank

    # chunk_size 实验：先用不同 ingestion.chunk_size 把同一语料摄取到不同 collection，
    # 再逐个跑并标注 label
    python scripts/experiment.py --collection chunk512 --label "chunk_size=512"

    # 保存机器可读结果供后续 diff
    python scripts/experiment.py --out data/experiments/run1.json

退出码：
    0 - 成功
    1 - 实验失败
    2 - 配置错误
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

# 保证以 `python scripts/experiment.py` 直接运行时也能 import src
_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
sys.path.insert(0, str(_REPO_ROOT))

# Windows 控制台转 UTF-8。必须原地 reconfigure：pytest 下 sys.stdout/stderr 是捕获
# 对象，包装它们的 .buffer 会在 GC 时关闭流，直接搞挂整个测试会话。
if sys.platform == "win32":
    for _stream in (sys.stdout, sys.stderr):
        _reconfigure = getattr(_stream, "reconfigure", None)
        if _reconfigure is not None:
            try:
                _reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):
                pass

ALL_VARIANTS = ("dense", "sparse", "hybrid", "hybrid_rerank")
DEFAULT_VARIANTS = ("dense", "sparse", "hybrid")


# golden test set 加载
@dataclass
class TestCase:
    """One golden query plus its ground truth."""

    query: str
    expected_chunk_ids: list[str] = field(default_factory=list)
    expected_sources: list[str] = field(default_factory=list)
    expected_keywords: list[str] = field(default_factory=list)
    keyword_match: str = "all"  # "all" (AND) or "any" (OR)
    tags: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TestCase:
        return cls(
            query=str(data["query"]),
            expected_chunk_ids=[str(x) for x in data.get("expected_chunk_ids") or []],
            expected_sources=[str(x) for x in data.get("expected_sources") or []],
            expected_keywords=[str(x) for x in data.get("expected_keywords") or []],
            keyword_match=str(data.get("keyword_match") or "all").lower(),
            tags=[str(x) for x in data.get("tags") or []],
        )

    @property
    def has_ground_truth(self) -> bool:
        return bool(
            self.expected_chunk_ids or self.expected_sources or self.expected_keywords
        )


def load_test_cases(path: str | Path) -> list[TestCase]:
    """Load golden test cases, skipping cases without any ground truth."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Golden test set not found: {p}")

    data = json.loads(p.read_text(encoding="utf-8"))
    raw_cases = data.get("test_cases") if isinstance(data, dict) else data
    if not raw_cases:
        raise ValueError(f"No test_cases found in {p}")

    cases: list[TestCase] = []
    skipped: list[str] = []
    for raw in raw_cases:
        tc = TestCase.from_dict(raw)
        if tc.has_ground_truth:
            cases.append(tc)
        else:
            skipped.append(tc.query)

    if skipped:
        print(
            f"⚠️  Skipped {len(skipped)} case(s) with no ground truth "
            f"(expected_chunk_ids / expected_sources / expected_keywords all empty):",
            file=sys.stderr,
        )
        for q in skipped:
            print(f"     - {q}", file=sys.stderr)

    if not cases:
        raise ValueError(
            "Every test case lacks ground truth, so retrieval metrics would all "
            "be 0. Fill in expected_keywords (recommended) or expected_sources."
        )
    return cases


# 相关性判定
def _source_name(metadata: dict[str, Any]) -> str:
    """Best-effort original file name for a chunk."""
    for key in ("original_filename", "source_name", "source_path", "source"):
        value = metadata.get(key)
        if value:
            return Path(str(value)).name
    return ""


def is_relevant(result: Any, case: TestCase) -> bool:
    """Return True when *result* satisfies any ground-truth channel of *case*."""
    chunk_id = str(getattr(result, "chunk_id", "") or "")
    metadata = getattr(result, "metadata", None) or {}
    text = str(getattr(result, "text", "") or "")

    if case.expected_chunk_ids and chunk_id in case.expected_chunk_ids:
        return True

    if case.expected_sources:
        name = _source_name(metadata)
        if name and any(name == Path(s).name for s in case.expected_sources):
            return True

    if case.expected_keywords:
        # Search the chunk text plus the title/summary metadata the enricher adds.
        haystack = " ".join(
            [
                text,
                str(metadata.get("title", "") or ""),
                str(metadata.get("summary", "") or ""),
            ]
        )
        hits = [kw for kw in case.expected_keywords if kw in haystack]
        if case.keyword_match == "any":
            if hits:
                return True
        elif len(hits) == len(case.expected_keywords):
            return True

    return False


# 指标计算
@dataclass
class CaseOutcome:
    query: str
    tags: list[str]
    hit: float
    reciprocal_rank: float
    precision: float
    first_hit_rank: int | None
    n_relevant: int
    n_returned: int
    latency_ms: float
    top1_snippet: str


def score_case(
    case: TestCase, results: Sequence[Any], latency_ms: float, top_k: int
) -> CaseOutcome:
    """Compute per-query retrieval metrics from an ordered result list."""
    truncated = list(results)[:top_k]
    flags = [is_relevant(r, case) for r in truncated]
    n_relevant = sum(1 for f in flags if f)

    first_hit_rank: int | None = None
    for idx, flag in enumerate(flags, start=1):
        if flag:
            first_hit_rank = idx
            break

    top1 = ""
    if truncated:
        top1 = str(getattr(truncated[0], "text", "") or "").replace("\n", " ")[:80]

    return CaseOutcome(
        query=case.query,
        tags=case.tags,
        hit=1.0 if first_hit_rank else 0.0,
        reciprocal_rank=(1.0 / first_hit_rank) if first_hit_rank else 0.0,
        precision=(n_relevant / len(truncated)) if truncated else 0.0,
        first_hit_rank=first_hit_rank,
        n_relevant=n_relevant,
        n_returned=len(truncated),
        latency_ms=latency_ms,
    top1_snippet=top1,
    )


def aggregate(outcomes: Sequence[CaseOutcome]) -> dict[str, float]:
    """Average per-query metrics into a variant-level summary."""
    if not outcomes:
        return {}
    latencies = sorted(o.latency_ms for o in outcomes)
    p95_index = max(0, int(round(0.95 * (len(latencies) - 1))))
    return {
        "hit_rate": sum(o.hit for o in outcomes) / len(outcomes),
        "mrr": sum(o.reciprocal_rank for o in outcomes) / len(outcomes),
        "precision": sum(o.precision for o in outcomes) / len(outcomes),
        "avg_first_hit_rank": (
            statistics.fmean([o.first_hit_rank for o in outcomes if o.first_hit_rank])
            if any(o.first_hit_rank for o in outcomes)
            else 0.0
        ),
        "latency_p50_ms": statistics.median(latencies),
        "latency_p95_ms": latencies[p95_index],
    }


# 组件装配
class CachingEmbedding:
    """Wrap an embedding client with a per-run cache.

    The same golden queries are embedded once per variant; caching keeps the
    A/B run cheap and removes provider jitter from the latency comparison.
    """

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self._cache: dict[str, list[float]] = {}
        self.calls = 0
        self.hits = 0

    def embed(self, texts: list[str], trace: Any = None, **kwargs: Any) -> list[list[float]]:
        missing = [t for t in texts if t not in self._cache]
        if missing:
            self.calls += 1
            vectors = self._inner.embed(missing, trace=trace, **kwargs)
            for text, vector in zip(missing, vectors):
                self._cache[text] = vector
        else:
            self.hits += 1
        return [self._cache[t] for t in texts]

    def get_dimension(self) -> int:
        return self._inner.get_dimension()

    def __getattr__(self, item: str) -> Any:
        return getattr(self._inner, item)


def variant_settings(base: Any, variant: str) -> Any:
    """Derive a frozen Settings copy that expresses *variant*."""
    retrieval = base.retrieval
    rerank = base.rerank

    if variant == "dense":
        retrieval = replace(retrieval, enable_dense=True, enable_sparse=False)
        rerank = replace(rerank, enabled=False)
    elif variant == "sparse":
        retrieval = replace(retrieval, enable_dense=False, enable_sparse=True)
        rerank = replace(rerank, enabled=False)
    elif variant == "hybrid":
        retrieval = replace(retrieval, enable_dense=True, enable_sparse=True)
        rerank = replace(rerank, enabled=False)
    elif variant == "hybrid_rerank":
        retrieval = replace(retrieval, enable_dense=True, enable_sparse=True)
        rerank = replace(rerank, enabled=True)
    else:
        raise ValueError(f"Unknown variant: {variant}")

    return replace(base, retrieval=retrieval, rerank=rerank)


def build_search(settings: Any, collection: str, embedding_client: Any):
    """Build (hybrid_search, reranker) for one variant."""
    from src.core.query_engine.dense_retriever import create_dense_retriever
    from src.core.query_engine.hybrid_search import create_hybrid_search
    from src.core.query_engine.query_processor import QueryProcessor
    from src.core.query_engine.reranker import create_core_reranker
    from src.core.query_engine.sparse_retriever import create_sparse_retriever
    from src.ingestion.storage.bm25_indexer import BM25Indexer
    from src.libs.vector_store.vector_store_factory import VectorStoreFactory

    vector_store = VectorStoreFactory.create(settings, collection_name=collection)

    dense_retriever = create_dense_retriever(
        settings=settings,
        embedding_client=embedding_client,
        vector_store=vector_store,
    )

    bm25_indexer = BM25Indexer(index_dir=f"data/db/bm25/{collection}")
    sparse_retriever = create_sparse_retriever(
        settings=settings,
        bm25_indexer=bm25_indexer,
        vector_store=vector_store,
    )
    sparse_retriever.default_collection = collection

    hybrid_search = create_hybrid_search(
        settings=settings,
        query_processor=QueryProcessor(),
        dense_retriever=dense_retriever,
        sparse_retriever=sparse_retriever,
    )

    reranker = create_core_reranker(settings=settings)
    return hybrid_search, reranker


def run_variant(
    variant: str,
    base_settings: Any,
    collection: str,
    embedding_client: Any,
    cases: Sequence[TestCase],
    top_k: int,
    sleep_ms: int = 0,
) -> dict[str, Any]:
    """Run every golden query through one retrieval configuration."""
    settings = variant_settings(base_settings, variant)
    hybrid_search, reranker = build_search(settings, collection, embedding_client)
    use_rerank = variant == "hybrid_rerank" and getattr(reranker, "is_enabled", False)

    if variant == "hybrid_rerank" and not use_rerank:
        print(
            f"⚠️  variant '{variant}': reranker is not usable with the current "
            "config (check rerank.provider / api_key); results equal plain hybrid.",
            file=sys.stderr,
        )

    outcomes: list[CaseOutcome] = []
    errors: list[str] = []
    rerank_fallbacks = 0

    for case in cases:
        if sleep_ms:
            time.sleep(sleep_ms / 1000.0)
        t0 = time.perf_counter()
        try:
            # Rerank needs a deeper candidate pool than it finally returns.
            candidate_k = top_k * 2 if use_rerank else top_k
            results = hybrid_search.search(query=case.query, top_k=candidate_k)
            results = results if isinstance(results, list) else results.results
            if use_rerank:
                rr = reranker.rerank(query=case.query, results=results, top_k=top_k)
                results = rr.results
                # A silent fallback (rate limit, timeout, bad JSON) returns the
                # fused order untouched. Counting it keeps the metric honest:
                # otherwise a fully degraded run looks like a working reranker.
                if getattr(rr, "used_fallback", False):
                    rerank_fallbacks += 1
        except Exception as exc:  # keep the matrix running on a single bad query
            errors.append(f"{case.query[:40]}: {exc}")
            results = []
        latency_ms = (time.perf_counter() - t0) * 1000.0
        outcomes.append(score_case(case, results, latency_ms, top_k))

    return {
        "variant": variant,
        "metrics": aggregate(outcomes),
        "outcomes": outcomes,
        "errors": errors,
        "used_rerank": use_rerank,
        "rerank_fallbacks": rerank_fallbacks,
    }


# 结果输出
def print_summary(runs: Sequence[dict[str, Any]], top_k: int, label: str) -> None:
    """Print the side-by-side comparison table (markdown, paste-ready)."""
    print()
    print(f"## Retrieval A/B results{f' — {label}' if label else ''} (top_k={top_k})")
    print()
    header = (
        f"| {'variant':<14} | HitRate@k | MRR@k  | Precision@k | AvgFirstHitRank "
        "| P50 ms | P95 ms |"
    )
    print(header)
    print(
        "|" + "-" * 16 + "|" + "-" * 11 + "|" + "-" * 8 + "|" + "-" * 13 + "|"
        + "-" * 17 + "|" + "-" * 8 + "|" + "-" * 8 + "|"
    )
    for run in runs:
        m = run["metrics"]
        print(
            f"| {run['variant']:<14} | {m.get('hit_rate', 0):9.3f} "
            f"| {m.get('mrr', 0):6.3f} | {m.get('precision', 0):11.3f} "
            f"| {m.get('avg_first_hit_rank', 0):15.2f} "
            f"| {m.get('latency_p50_ms', 0):6.0f} | {m.get('latency_p95_ms', 0):6.0f} |"
        )
    print()

    baseline = next((r for r in runs if r["variant"] == "dense"), None)
    hybrid = next((r for r in runs if r["variant"] == "hybrid"), None)
    if baseline and hybrid and baseline["metrics"].get("mrr"):
        delta = hybrid["metrics"]["mrr"] - baseline["metrics"]["mrr"]
        pct = delta / baseline["metrics"]["mrr"] * 100
        print(
            f"hybrid vs dense: MRR {baseline['metrics']['mrr']:.3f} -> "
            f"{hybrid['metrics']['mrr']:.3f} ({pct:+.1f}%)"
        )

    for run in runs:
        if run.get("used_rerank") and run.get("rerank_fallbacks"):
            print(
                f"⚠️  variant '{run['variant']}': {run['rerank_fallbacks']}/"
                f"{len(run['outcomes'])} queries silently fell back to the fused "
                "order (rerank backend failed) — treat its metrics as a lower bound."
            )

    for run in runs:
        if run["errors"]:
            print(f"\n❌ errors in variant '{run['variant']}':")
            for err in run["errors"]:
                print(f"   - {err}")


def print_per_query(runs: Sequence[dict[str, Any]]) -> None:
    """Print per-query first-hit ranks so bad cases are easy to spot."""
    print("\n### Per-query first-hit rank (— = miss)\n")
    variants = [r["variant"] for r in runs]
    print("| query | " + " | ".join(variants) + " |")
    print("|" + "-" * 7 + "|" + "|".join("-" * (len(v) + 2) for v in variants) + "|")
    for idx, outcome in enumerate(runs[0]["outcomes"]):
        cells = []
        for run in runs:
            rank = run["outcomes"][idx].first_hit_rank
            cells.append(str(rank) if rank else "—")
        print(f"| {outcome.query[:34]} | " + " | ".join(cells) + " |")


def dump_json(path: str, runs: Sequence[dict[str, Any]], meta: dict[str, Any]) -> None:
    """Persist results so two runs (e.g. two chunk sizes) can be diffed later."""
    payload = {
        "meta": meta,
        "runs": [
            {
                "variant": run["variant"],
                "used_rerank": run["used_rerank"],
                "rerank_fallbacks": run.get("rerank_fallbacks", 0),
                "metrics": run["metrics"],
                "errors": run["errors"],
                "per_query": [
                    {
                        "query": o.query,
                        "tags": o.tags,
                        "hit": o.hit,
                        "reciprocal_rank": o.reciprocal_rank,
                        "precision": o.precision,
                        "first_hit_rank": o.first_hit_rank,
                        "n_relevant": o.n_relevant,
                        "n_returned": o.n_returned,
                        "latency_ms": round(o.latency_ms, 2),
                        "top1_snippet": o.top1_snippet,
                    }
                    for o in run["outcomes"]
                ],
            }
            for run in runs
        ],
    }
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n💾 Saved results to {out}")


# CLI
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run A/B experiments across retrieval strategies.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--test-set",
        default="tests/fixtures/golden_test_set.json",
        help="Golden test set JSON (default: tests/fixtures/golden_test_set.json)",
    )
    parser.add_argument(
        "--collection", default="default", help="Collection to search (default: default)"
    )
    parser.add_argument(
        "--variants",
        default=",".join(DEFAULT_VARIANTS),
        help=f"Comma separated subset of {','.join(ALL_VARIANTS)}",
    )
    parser.add_argument("--top-k", type=int, default=10, help="Cutoff k (default: 10)")
    parser.add_argument(
        "--label", default="", help="Free-form run label, e.g. 'chunk_size=512'"
    )
    parser.add_argument("--out", default=None, help="Write results to this JSON file")
    parser.add_argument(
        "--per-query", action="store_true", help="Also print the per-query rank table"
    )
    parser.add_argument("--config", default=None, help="Path to settings.yaml")
    parser.add_argument(
        "--sleep-ms",
        type=int,
        default=0,
        help="Pause between queries, e.g. 4000 to stay under provider rate limits",
    )
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="Skip query-embedding warmup (latency then includes the first "
        "embedding call, which makes variants incomparable)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    unknown = [v for v in variants if v not in ALL_VARIANTS]
    if unknown:
        print(
            f"❌ Unknown variant(s): {', '.join(unknown)}. "
            f"Choose from {', '.join(ALL_VARIANTS)}.",
            file=sys.stderr,
        )
        return 2

    try:
        from src.core.settings import load_settings
        from src.libs.embedding.embedding_factory import EmbeddingFactory

        settings = load_settings(args.config) if args.config else load_settings()
    except Exception as exc:
        print(f"❌ Configuration error: {exc}", file=sys.stderr)
        return 2

    try:
        cases = load_test_cases(args.test_set)
    except Exception as exc:
        print(f"❌ Test set error: {exc}", file=sys.stderr)
        return 2

    print(
        f"🔬 {len(cases)} golden queries × {len(variants)} variants "
        f"on collection '{args.collection}' (top_k={args.top_k})"
    )

    try:
        embedding_client = CachingEmbedding(EmbeddingFactory.create(settings))
    except Exception as exc:
        print(f"❌ Failed to create embedding client: {exc}", file=sys.stderr)
        return 2

    runs: list[dict[str, Any]] = []
    if not args.no_warmup:
        # Embed every query once up front. Otherwise whichever dense-using
        # variant runs first pays the provider round-trip and looks slower,
        # so the latency column would rank variants by execution order.
        try:
            embedding_client.embed([c.query for c in cases])
            print("   ✓ query embeddings warmed up")
        except Exception as exc:
            print(f"⚠️  Warmup failed ({exc}); latency numbers will be skewed.", file=sys.stderr)

    for variant in variants:
        print(f"   ▶ running variant: {variant}")
        try:
            runs.append(
                run_variant(
                    variant=variant,
                    base_settings=settings,
                    collection=args.collection,
                    embedding_client=embedding_client,
                    cases=cases,
                    top_k=args.top_k,
                    sleep_ms=args.sleep_ms,
                )
            )
        except Exception as exc:
            print(f"❌ Variant '{variant}' failed: {exc}", file=sys.stderr)
            return 1

    print_summary(runs, args.top_k, args.label)
    if args.per_query:
        print_per_query(runs)

    print(
        f"\n(embedding provider calls: {embedding_client.calls}, "
        f"fully-cached lookups: {embedding_client.hits})"
    )

    if args.out:
        dump_json(
            args.out,
            runs,
            {
                "label": args.label,
                "collection": args.collection,
                "top_k": args.top_k,
                "test_set": args.test_set,
                "n_cases": len(cases),
                "embedding_model": getattr(settings.embedding, "model", ""),
                "rrf_k": getattr(settings.retrieval, "rrf_k", None),
                "chunk_size": getattr(
                    getattr(settings, "ingestion", None), "chunk_size", None
                ),
            },
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
