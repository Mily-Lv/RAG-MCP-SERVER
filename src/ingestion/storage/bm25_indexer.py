"""BM25 索引器：构建、持久化与查询倒排索引。"""

import json
import math
from pathlib import Path
from typing import Any


class BM25Indexer:
    """构建并查询 BM25 倒排索引，索引以 JSON 持久化到 index_dir。

    索引结构为 metadata（num_docs / avg_doc_length / total_terms）+ index，后者每个
    词项存 idf、df 与 postings 列表（chunk_id / tf / doc_length / doc_hash）。
    IDF 公式：log((N - df + 0.5) / (df + 0.5))。相同语料重建得到相同结果。
    """

    def __init__(
        self,
        index_dir: str = "data/db/bm25",
        k1: float = 1.5,
        b: float = 0.75,
    ):
        """初始化索引器。

        Args:
            index_dir: 索引文件目录
            k1: BM25 词频饱和参数
            b: BM25 长度归一化参数，取值 [0, 1]
        """
        if k1 <= 0:
            raise ValueError(f"k1 must be > 0, got {k1}")
        if not 0 <= b <= 1:
            raise ValueError(f"b must be in [0, 1], got {b}")

        self.index_dir = Path(index_dir)
        self.k1 = k1
        self.b = b

        self._index: dict[str, dict[str, Any]] = {}
        self._metadata: dict[str, Any] = {}

    def build(
        self,
        term_stats: list[dict[str, Any]],
        collection: str = "default",
        trace: Any | None = None,
    ) -> None:
        """从词项统计全量构建索引并落盘。

        Args:
            term_stats: SparseEncoder.encode() 的输出，可选携带 doc_hash
            collection: collection 名，决定索引文件名
            trace: 可选 TraceContext
        """
        if not term_stats:
            raise ValueError("Cannot build index from empty term_stats")

        self._validate_term_stats(term_stats)

        num_docs = len(term_stats)
        total_length = sum(stat["doc_length"] for stat in term_stats)
        avg_doc_length = total_length / num_docs if num_docs > 0 else 0.0

        doc_freq: dict[str, int] = {}
        for stat in term_stats:
            for term in stat["term_frequencies"].keys():
                doc_freq[term] = doc_freq.get(term, 0) + 1

        index: dict[str, dict[str, Any]] = {}

        for term, df in doc_freq.items():
            idf = self._calculate_idf(num_docs, df)

            postings = []
            for stat in term_stats:
                tf = stat["term_frequencies"].get(term, 0)
                if tf > 0:
                    posting = {
                        "chunk_id": stat["chunk_id"],
                        "tf": tf,
                        "doc_length": stat["doc_length"],
                    }
                    # 存下 doc_hash 才能在重新摄取时按文档成组删除旧 posting
                    if "doc_hash" in stat:
                        posting["doc_hash"] = stat["doc_hash"]
                    postings.append(posting)

            index[term] = {
                "idf": idf,
                "df": df,
                "postings": postings
            }

        self._metadata = {
            "num_docs": num_docs,
            "avg_doc_length": avg_doc_length,
            "total_terms": len(index),
            "collection": collection,
        }

        self._index = index

        self._save(collection)

    def load(
        self,
        collection: str = "default",
        trace: Any | None = None,
    ) -> bool:
        """从磁盘加载索引，文件不存在返回 False，内容损坏抛 ValueError。"""
        index_path = self._get_index_path(collection)

        if not index_path.exists():
            return False

        try:
            with open(index_path, encoding='utf-8') as f:
                data = json.load(f)

            if "metadata" not in data or "index" not in data:
                raise ValueError("Invalid index file structure: missing metadata or index")

            self._metadata = data["metadata"]
            self._index = data["index"]

            return True

        except json.JSONDecodeError as e:
            raise ValueError(f"Corrupted index file at {index_path}: {e}")

    def query(
        self,
        query_terms: list[str],
        top_k: int = 10,
        trace: Any | None = None,
    ) -> list[dict[str, Any]]:
        """用 BM25 打分检索，返回按分数降序的 [{chunk_id, score}]。"""
        if not self._index:
            raise ValueError("Index not loaded. Call load() or build() first.")

        if not query_terms:
            raise ValueError("query_terms cannot be empty")

        # 建索引时 SparseEncoder 已转小写，查询端必须保持一致否则无法命中
        query_terms = [t.lower() for t in query_terms]

        scores: dict[str, float] = {}

        for term in query_terms:
            if term not in self._index:
                continue

            term_data = self._index[term]
            idf = term_data["idf"]

            for posting in term_data["postings"]:
                chunk_id = posting["chunk_id"]
                tf = posting["tf"]
                doc_length = posting["doc_length"]

                term_score = self._calculate_bm25_score(
                    tf=tf,
                    doc_length=doc_length,
                    avg_doc_length=self._metadata["avg_doc_length"],
                    idf=idf
                )

                scores[chunk_id] = scores.get(chunk_id, 0.0) + term_score

        sorted_results = sorted(
            [{"chunk_id": cid, "score": score} for cid, score in scores.items()],
            key=lambda x: x["score"],
            reverse=True
        )

        return sorted_results[:top_k]

    def rebuild(
        self,
        term_stats: list[dict[str, Any]],
        collection: str = "default",
        trace: Any | None = None,
    ) -> None:
        """全量重建索引（build 的同义入口，仅为表达意图）。"""
        self.build(term_stats, collection, trace)

    def add_documents(
        self,
        term_stats: list[dict[str, Any]],
        collection: str = "default",
        chunk_id_prefix: str | None = None,
        doc_hash: str | None = None,
        doc_id: str | None = None,
        trace: Any | None = None,
    ) -> None:
        """增量写入文档：先清除同一文档的旧 posting，再合并重建。

        清除策略按可靠度递降：
        1. doc_hash（推荐）—— 文件内容 SHA256，即使 source_path 变了（如 /tmp/ 下
           重新摄取）仍能准确匹配。
        2. chunk_id_prefix —— 按 chunk_id 前缀（8 位 source_hash）删除，仅当
           source_path 不变时成立。
        3. doc_id（遗留参数）—— 传的是文件内容 hash，却按 chunk_id 前缀匹配，
           两者格式不同，会静默清除失败；新代码请用 doc_hash。
        """
        if not term_stats:
            return

        self._validate_term_stats(term_stats)

        if not self._index:
            self.load(collection)

        # SparseEncoder 不产出 doc_hash，由流水线传入后在此注入以便写进 posting
        if doc_hash:
            for stat in term_stats:
                stat["doc_hash"] = doc_hash

        if self._index:
            if doc_hash:
                self.remove_by_doc_hash(doc_hash, collection)
            else:
                effective_prefix = chunk_id_prefix or doc_id
                if effective_prefix:
                    self.remove_document(effective_prefix, collection)

        # 索引只存倒排结构，增量合并前需先从 postings 反推出原有的 per-chunk 统计
        existing_stats: dict[str, dict[str, Any]] = {}
        for term, term_data in self._index.items():
            for posting in term_data["postings"]:
                cid = posting["chunk_id"]
                if cid not in existing_stats:
                    stat = {
                        "chunk_id": cid,
                        "term_frequencies": {},
                        "doc_length": posting["doc_length"],
                    }
                    if "doc_hash" in posting:
                        stat["doc_hash"] = posting["doc_hash"]
                    existing_stats[cid] = stat
                existing_stats[cid]["term_frequencies"][term] = posting["tf"]

        combined = list(existing_stats.values()) + list(term_stats)

        self.build(combined, collection, trace)

    def remove_by_doc_hash(
        self,
        doc_hash: str,
        collection: str = "default",
    ) -> bool:
        """按 doc_hash 删除同一文档的全部 posting，返回是否有删除。

        首选删除方式：doc_hash 是文件内容 SHA256，不随摄取时的 source_path 变化。
        """
        if not self._index:
            if not self.load(collection):
                return False

        removed_any = False
        terms_to_delete: list[str] = []

        for term, term_data in self._index.items():
            original_len = len(term_data["postings"])
            term_data["postings"] = [
                p for p in term_data["postings"]
                if p.get("doc_hash") != doc_hash
            ]
            if len(term_data["postings"]) < original_len:
                removed_any = True
            if not term_data["postings"]:
                terms_to_delete.append(term)
            else:
                term_data["df"] = len(term_data["postings"])

        for term in terms_to_delete:
            del self._index[term]

        if removed_any:
            self._recalculate_and_save(collection)

        return removed_any

    def remove_document(
        self,
        chunk_id_prefix: str,
        collection: str = "default",
    ) -> bool:
        """按 chunk_id 前缀删除 posting，返回是否有删除。

        chunk_id_prefix 应为 chunk_id 首段的 8 位 source_hash（即 sha256(source_path)
        前 8 位）；传入文件内容 hash 不会匹配。跳摄取路径可变的场景请用
        remove_by_doc_hash()。
        """
        if not self._index:
            if not self.load(collection):
                return False

        removed_any = False
        terms_to_delete: list[str] = []

        for term, term_data in self._index.items():
            original_len = len(term_data["postings"])
            term_data["postings"] = [
                p for p in term_data["postings"]
                if not p["chunk_id"].startswith(chunk_id_prefix)
            ]
            if len(term_data["postings"]) < original_len:
                removed_any = True
            if not term_data["postings"]:
                terms_to_delete.append(term)
            else:
                term_data["df"] = len(term_data["postings"])

        for term in terms_to_delete:
            del self._index[term]

        if removed_any:
            self._recalculate_and_save(collection)

        return removed_any

    # ===== 内部辅助方法 =====

    def _recalculate_and_save(self, collection: str) -> None:
        """删过 posting 后重算全局统计与 IDF 并落盘。"""
        all_chunk_ids: set[str] = set()
        total_length = 0
        for td in self._index.values():
            for p in td["postings"]:
                all_chunk_ids.add(p["chunk_id"])
                total_length += p["doc_length"]

        num_docs = len(all_chunk_ids)
        avg_doc_length = total_length / num_docs if num_docs else 0.0

        # N 变了，IDF 必须重算，否则打分会沿用已失效的语料规模
        for td in self._index.values():
            td["idf"] = self._calculate_idf(num_docs, td["df"])

        self._metadata = {
            "num_docs": num_docs,
            "avg_doc_length": avg_doc_length,
            "total_terms": len(self._index),
            "collection": collection,
        }
        self._save(collection)

    def _calculate_idf(self, num_docs: int, df: int) -> float:
        """IDF = log((N - df + 0.5) / (df + 0.5))，极常见词可能为负值。"""
        return math.log((num_docs - df + 0.5) / (df + 0.5))

    def _calculate_bm25_score(
        self,
        tf: int,
        doc_length: int,
        avg_doc_length: float,
        idf: float
    ) -> float:
        """单词项得分：idf * tf(k1+1) / (tf + k1(1-b + b*doc_length/avg_doc_length))。"""
        # 空索引时 avg 为 0，除零保护
        if avg_doc_length == 0:
            avg_doc_length = 1.0

        numerator = tf * (self.k1 + 1)
        denominator = tf + self.k1 * (1 - self.b + self.b * (doc_length / avg_doc_length))

        return idf * (numerator / denominator)

    def _validate_term_stats(self, term_stats: list[dict[str, Any]]) -> None:
        """校验 term_stats 结构，不合法抛 ValueError。"""
        for i, stat in enumerate(term_stats):
            if not isinstance(stat, dict):
                raise ValueError(f"term_stats[{i}] must be a dict, got {type(stat)}")

            required_fields = ["chunk_id", "term_frequencies", "doc_length"]
            for field in required_fields:
                if field not in stat:
                    raise ValueError(f"term_stats[{i}] missing required field: {field}")

            if not isinstance(stat["term_frequencies"], dict):
                raise ValueError(
                    f"term_stats[{i}]['term_frequencies'] must be dict, "
                    f"got {type(stat['term_frequencies'])}"
                )

            if not isinstance(stat["doc_length"], int) or stat["doc_length"] < 0:
                raise ValueError(
                    f"term_stats[{i}]['doc_length'] must be non-negative int, "
                    f"got {stat['doc_length']}"
                )

    def _get_index_path(self, collection: str) -> Path:
        """返回指定 collection 的索引文件路径。"""
        return self.index_dir / f"{collection}_bm25.json"

    def _save(self, collection: str) -> None:
        """将索引写入磁盘。"""
        self.index_dir.mkdir(parents=True, exist_ok=True)

        index_path = self._get_index_path(collection)

        data = {
            "metadata": self._metadata,
            "index": self._index
        }

        # 先写临时文件再原子 rename：写到一半崩溃不会留下损坏的索引
        temp_path = index_path.with_suffix('.tmp')
        try:
            with open(temp_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)

            temp_path.replace(index_path)

        except Exception:
            if temp_path.exists():
                temp_path.unlink()
            raise
