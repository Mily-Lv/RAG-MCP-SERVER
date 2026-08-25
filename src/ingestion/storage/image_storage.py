"""图片存储：文件落盘 + SQLite 索引，供多模态 RAG 检索图片。"""

import shutil
import sqlite3
from datetime import datetime, timezone
from pathlib import Path


class ImageStorage:
    """以 SQLite 为索引的图片存储管理器。

    文件按 data/images/{collection}/ 分目录存放实现命名空间隔离；索引表 image_index
    以 image_id 为主键，并在 collection 与 doc_hash 上建索引。SQLite 启用 WAL 模式
    以支持读写并发；重复写入同一 image_id 为幂等更新。
    """

    def __init__(
        self,
        db_path: str = "data/db/image_index.db",
        images_root: str = "data/images"
    ):
        """初始化存储，必要时创建数据库与目录。"""
        self.db_path = db_path
        self.images_root = Path(images_root)
        self._conn = None
        self._ensure_database()

    def close(self) -> None:
        """关闭数据库连接。"""
        if self._conn:
            self._conn.close()
            self._conn = None

    def __del__(self):
        """对象销毁时关闭连接。"""
        self.close()

    def _ensure_database(self) -> None:
        """创建数据库文件、图片目录与表结构（已存在则跳过）。"""
        db_file = Path(self.db_path)
        db_file.parent.mkdir(parents=True, exist_ok=True)

        self.images_root.mkdir(parents=True, exist_ok=True)

        conn = sqlite3.connect(self.db_path)
        try:
            # WAL 模式：摄取进程写入时 Dashboard 等读进程不会被阻塞
            conn.execute("PRAGMA journal_mode=WAL")

            conn.execute("""
                CREATE TABLE IF NOT EXISTS image_index (
                    image_id TEXT PRIMARY KEY,
                    file_path TEXT NOT NULL,
                    collection TEXT,
                    doc_hash TEXT,
                    page_num INTEGER,
                    created_at TEXT NOT NULL
                )
            """)

            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_collection
                ON image_index(collection)
            """)

            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_doc_hash
                ON image_index(doc_hash)
            """)

            conn.commit()
        finally:
            conn.close()

    def save_image(
        self,
        image_id: str,
        image_data: bytes | Path | str,
        collection: str | None = None,
        doc_hash: str | None = None,
        page_num: int | None = None,
        extension: str = "png"
    ) -> str:
        """写入图片文件并登记索引，返回存储路径。

        幂等：同一 image_id 重复调用会覆盖文件并更新元数据。

        Args:
            image_id: 图片唯一标识
            image_data: 图片字节，或源文件路径
            collection: 所属 collection，缺省归入 default
            doc_hash: 源文档指纹，用于追溯与按文档批量删除
            page_num: 源页码
            extension: 文件扩展名（不带点）
        """
        if not image_id or not image_id.strip():
            raise ValueError("image_id cannot be empty")

        if collection:
            collection_dir = self.images_root / collection
        else:
            collection_dir = self.images_root / "default"

        collection_dir.mkdir(parents=True, exist_ok=True)

        image_filename = f"{image_id}.{extension}"
        image_path = collection_dir / image_filename

        try:
            if isinstance(image_data, bytes):
                image_path.write_bytes(image_data)
            elif isinstance(image_data, (Path, str)):
                source_path = Path(image_data)
                if not source_path.exists():
                    raise FileNotFoundError(f"Source image not found: {source_path}")
                shutil.copy2(source_path, image_path)
            else:
                raise ValueError(f"Unsupported image_data type: {type(image_data)}")
        except Exception as e:
            raise OSError(f"Failed to save image {image_id}: {e}")

        # 存绝对路径：相对路径在临时目录场景（测试）下回查会失败
        stored_path = str(image_path.resolve())

        now = datetime.now(timezone.utc).isoformat()

        conn = sqlite3.connect(self.db_path)
        try:
            # INSERT OR REPLACE 保证重复摄取不会主键冲突
            conn.execute("""
                INSERT OR REPLACE INTO image_index
                (image_id, file_path, collection, doc_hash, page_num, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (image_id, stored_path, collection, doc_hash, page_num, now))

            conn.commit()
        except sqlite3.Error as e:
            raise RuntimeError(f"Failed to register image {image_id}: {e}")
        finally:
            conn.close()

        return stored_path

    def register_image(
        self,
        image_id: str,
        file_path: Path | str,
        collection: str | None = None,
        doc_hash: str | None = None,
        page_num: int | None = None
    ) -> str:
        """只登记已存在的图片文件，不复制不移动。

        用于 PdfLoader 等组件已自行落盘的图片，此处仅补上索引。
        """
        if not image_id or not image_id.strip():
            raise ValueError("image_id cannot be empty")

        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Image file not found: {file_path}")

        stored_path = str(path.resolve())

        now = datetime.now(timezone.utc).isoformat()

        conn = sqlite3.connect(self.db_path)
        try:
            conn.execute("""
                INSERT OR REPLACE INTO image_index
                (image_id, file_path, collection, doc_hash, page_num, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (image_id, stored_path, collection, doc_hash, page_num, now))

            conn.commit()
        except sqlite3.Error as e:
            raise RuntimeError(f"Failed to register image {image_id}: {e}")
        finally:
            conn.close()

        return stored_path

    def get_image_path(self, image_id: str) -> str | None:
        """按 image_id 查图片路径，不存在返回 None。"""
        conn = sqlite3.connect(self.db_path)
        try:
            cursor = conn.execute(
                "SELECT file_path FROM image_index WHERE image_id = ?",
                (image_id,)
            )
            result = cursor.fetchone()
            return result[0] if result else None
        finally:
            conn.close()

    def image_exists(self, image_id: str) -> bool:
        """判断图片是否已登记。"""
        return self.get_image_path(image_id) is not None

    def list_images(
        self,
        collection: str | None = None,
        doc_hash: str | None = None
    ) -> list[dict[str, any]]:
        """按 collection / doc_hash 可选过滤列出图片元数据，按创建时间升序。"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row

        try:
            query = "SELECT * FROM image_index WHERE 1=1"
            params = []

            if collection is not None:
                query += " AND collection = ?"
                params.append(collection)

            if doc_hash is not None:
                query += " AND doc_hash = ?"
                params.append(doc_hash)

            query += " ORDER BY created_at ASC"

            cursor = conn.execute(query, params)
            rows = cursor.fetchall()

            return [dict(row) for row in rows]
        finally:
            conn.close()

    def delete_image(self, image_id: str, remove_file: bool = True) -> bool:
        """删除索引记录，remove_file 为 True 时一并删文件；未找到返回 False。"""
        file_path = self.get_image_path(image_id)

        if file_path is None:
            return False

        conn = sqlite3.connect(self.db_path)
        try:
            cursor = conn.execute(
                "DELETE FROM image_index WHERE image_id = ?",
                (image_id,)
            )
            conn.commit()
            deleted = cursor.rowcount > 0
        except sqlite3.Error:
            return False
        finally:
            conn.close()

        if remove_file and deleted:
            try:
                Path(file_path).unlink(missing_ok=True)
            except Exception:
                # 索引已删除即视为成功；文件删不掉不应把调用方拖入失败
                pass

        return deleted

    def get_collection_stats(self, collection: str) -> dict[str, any]:
        """统计指定 collection 的图片数与占用字节数。"""
        images = self.list_images(collection=collection)

        total_size = 0
        for img in images:
            try:
                file_path = Path(img["file_path"])
                if file_path.exists():
                    total_size += file_path.stat().st_size
            except Exception:
                pass

        return {
            "total_images": len(images),
            "total_size_bytes": total_size
        }
