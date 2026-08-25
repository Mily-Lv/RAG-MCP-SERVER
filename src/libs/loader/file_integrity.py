"""基于 SHA256 指纹 + SQLite 记录的文件完整性跟踪，用于增量摄取时跳过未变更的文件。

已成功处理的文件在后续运行中跳过；失败记录仍会保留但不跳过，以便重试。
数据库开启 WAL 模式以支持并发读写。
"""

import hashlib
import sqlite3
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class FileIntegrityChecker(ABC):
    """文件完整性检查器接口：记录哪些文件已成功处理，以实现增量摄取。"""

    @abstractmethod
    def compute_sha256(self, file_path: str) -> str:
        """计算文件的 SHA256，返回 64 位十六进制字符串。"""
        pass

    @abstractmethod
    def should_skip(self, file_hash: str) -> bool:
        """该指纹对应的文件是否已成功处理过（即可跳过）。"""
        pass

    @abstractmethod
    def mark_success(
        self,
        file_hash: str,
        file_path: str,
        collection: str | None = None
    ) -> None:
        """将文件标记为处理成功。"""
        pass

    @abstractmethod
    def mark_failed(
        self,
        file_hash: str,
        file_path: str,
        error_msg: str
    ) -> None:
        """将文件标记为处理失败。失败记录不会被跳过，下次运行仍会重试。"""
        pass

    @abstractmethod
    def remove_record(self, file_hash: str) -> bool:
        """按指纹删除摄取记录；删成功返回 True，记录不存在返回 False。"""
        pass

    @abstractmethod
    def list_processed(
        self, collection: str | None = None
    ) -> list[dict[str, Any]]:
        """列出成功处理的文件。

        Args:
            collection: 可选的 collection 过滤；为 None 时返回全部成功记录。

        Returns:
            字典列表，键为 file_hash / file_path / collection / processed_at / updated_at。
        """
        pass


class SQLiteIntegrityChecker(FileIntegrityChecker):
    """SQLite 存储的文件完整性检查器，开启 WAL 模式以支持并发访问。

    表结构：
        ingestion_history (
            file_hash TEXT PRIMARY KEY,
            file_path TEXT NOT NULL,
            status TEXT NOT NULL,  -- 'success' 或 'failed'
            collection TEXT,
            error_msg TEXT,
            processed_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
    """

    def __init__(self, db_path: str):
        """初始化检查器，必要时创建数据库与表结构。"""
        self.db_path = db_path
        self._conn = None
        self._ensure_database()

    def close(self) -> None:
        """关闭数据库连接。"""
        if self._conn:
            self._conn.close()
            self._conn = None

    def __del__(self):
        self.close()

    def _ensure_database(self) -> None:
        """创建数据库文件与表结构（已存在则跳过）。"""
        db_file = Path(self.db_path)
        db_file.parent.mkdir(parents=True, exist_ok=True)

        conn = sqlite3.connect(self.db_path)
        try:
            # WAL 模式：允许读写并发，避免摄取与查询互锁
            conn.execute("PRAGMA journal_mode=WAL")

            conn.execute("""
                CREATE TABLE IF NOT EXISTS ingestion_history (
                    file_hash TEXT PRIMARY KEY,
                    file_path TEXT NOT NULL,
                    status TEXT NOT NULL,
                    collection TEXT,
                    error_msg TEXT,
                    processed_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
            """)

            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_status
                ON ingestion_history(status)
            """)

            conn.commit()
        finally:
            conn.close()

    def compute_sha256(self, file_path: str) -> str:
        """以 64KB 分块计算 SHA256，避免大文件一次载入内存。"""
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        if not path.is_file():
            raise OSError(f"Path is not a file: {file_path}")

        sha256_hash = hashlib.sha256()

        try:
            with open(file_path, "rb") as f:
                for chunk in iter(lambda: f.read(65536), b""):
                    sha256_hash.update(chunk)
        except Exception as e:
            raise OSError(f"Failed to read file {file_path}: {e}")

        return sha256_hash.hexdigest()

    def should_skip(self, file_hash: str) -> bool:
        """只有 status='success' 才跳过；失败记录保留以便重试。"""
        conn = sqlite3.connect(self.db_path)
        try:
            cursor = conn.execute(
                "SELECT status FROM ingestion_history WHERE file_hash = ?",
                (file_hash,)
            )
            result = cursor.fetchone()

            if result is None:
                return False

            return result[0] == "success"
        finally:
            conn.close()

    def mark_success(
        self,
        file_hash: str,
        file_path: str,
        collection: str | None = None
    ) -> None:
        """将文件标记为处理成功；保留首次 processed_at，重复调用幂等。"""
        now = datetime.now(timezone.utc).isoformat()

        conn = sqlite3.connect(self.db_path)
        try:
            # 先查已有记录，以便保留原始 processed_at
            cursor = conn.execute(
                "SELECT processed_at FROM ingestion_history WHERE file_hash = ?",
                (file_hash,)
            )
            result = cursor.fetchone()

            if result:
                conn.execute("""
                    UPDATE ingestion_history
                    SET file_path = ?,
                        status = 'success',
                        collection = ?,
                        error_msg = NULL,
                        updated_at = ?
                    WHERE file_hash = ?
                """, (file_path, collection, now, file_hash))
            else:
                conn.execute("""
                    INSERT INTO ingestion_history
                    (file_hash, file_path, status, collection, error_msg, processed_at, updated_at)
                    VALUES (?, ?, 'success', ?, NULL, ?, ?)
                """, (file_hash, file_path, collection, now, now))

            conn.commit()
        except sqlite3.Error as e:
            raise RuntimeError(f"Failed to mark success for {file_path}: {e}")
        finally:
            conn.close()

    def mark_failed(
        self,
        file_hash: str,
        file_path: str,
        error_msg: str
    ) -> None:
        """将文件标记为处理失败；失败记录不会被跳过，下次仍会重试。"""
        now = datetime.now(timezone.utc).isoformat()

        conn = sqlite3.connect(self.db_path)
        try:
            # 先查已有记录，以便保留原始 processed_at
            cursor = conn.execute(
                "SELECT processed_at FROM ingestion_history WHERE file_hash = ?",
                (file_hash,)
            )
            result = cursor.fetchone()

            if result:
                conn.execute("""
                    UPDATE ingestion_history
                    SET file_path = ?,
                        status = 'failed',
                        error_msg = ?,
                        updated_at = ?
                    WHERE file_hash = ?
                """, (file_path, error_msg, now, file_hash))
            else:
                conn.execute("""
                    INSERT INTO ingestion_history
                    (file_hash, file_path, status, collection, error_msg, processed_at, updated_at)
                    VALUES (?, ?, 'failed', NULL, ?, ?, ?)
                """, (file_hash, file_path, error_msg, now, now))

            conn.commit()
        except sqlite3.Error as e:
            raise RuntimeError(f"Failed to mark failure for {file_path}: {e}")
        finally:
            conn.close()

    def remove_record(self, file_hash: str) -> bool:
        """按指纹删除摄取记录；删成功返回 True，记录不存在返回 False。"""
        conn = sqlite3.connect(self.db_path)
        try:
            cursor = conn.execute(
                "DELETE FROM ingestion_history WHERE file_hash = ?",
                (file_hash,),
            )
            conn.commit()
            return cursor.rowcount > 0
        except sqlite3.Error as e:
            raise RuntimeError(f"Failed to remove record {file_hash}: {e}")
        finally:
            conn.close()

    def list_processed(
        self, collection: str | None = None
    ) -> list[dict[str, Any]]:
        """列出成功处理的文件，按 processed_at 升序；collection 为 None 时返回全部。"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            query = (
                "SELECT file_hash, file_path, collection, processed_at, updated_at "
                "FROM ingestion_history WHERE status = 'success'"
            )
            params: list[str] = []
            if collection is not None:
                query += " AND collection = ?"
                params.append(collection)
            query += " ORDER BY processed_at ASC"

            cursor = conn.execute(query, params)
            return [dict(row) for row in cursor.fetchall()]
        finally:
            conn.close()
