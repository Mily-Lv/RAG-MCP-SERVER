#!/usr/bin/env python
"""将文档摄取进知识库（文档级增量，已摄取且未变更的文件会自动跳过）。

用法：
    # 摄取单个文件
    python scripts/ingest.py --path documents/report.pdf --collection contracts

    # 递归摄取目录下所有支持的文档
    python scripts/ingest.py --path documents/ --collection technical_docs

    # 强制重建，忽略摄取历史
    python scripts/ingest.py --path documents/report.pdf --collection contracts --force

    # 指定配置文件
    python scripts/ingest.py --path documents/ --collection contracts --config custom_settings.yaml

退出码：
    0 - 全部成功
    1 - 部分文件失败
    2 - 全部失败或配置错误
"""

import argparse
import sys
from pathlib import Path

# 保证以 `python scripts/ingest.py` 直接运行时也能 import src
_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
sys.path.insert(0, str(_REPO_ROOT))

# Windows 控制台转 UTF-8。必须原地 reconfigure，不能替换 sys.stdout/stderr：
# 包装它们的 .buffer 会破坏 pytest 的捕获流。
if sys.platform == "win32":
    for _stream in (sys.stdout, sys.stderr):
        _reconfigure = getattr(_stream, "reconfigure", None)
        if _reconfigure is not None:
            try:
                _reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):
                pass

from src.core.settings import load_settings
from src.core.trace import TraceCollector, TraceContext
from src.ingestion.pipeline import IngestionPipeline, PipelineResult
from src.libs.loader.loader_factory import SUPPORTED_EXTENSIONS
from src.observability.logger import get_logger

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(
        description="Ingest documents into the RAG-MCP-SERVER knowledge hub.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )

    parser.add_argument(
        "--path", "-p",
        required=True,
        help="Path to file or directory to ingest. "
             "If directory, processes all supported document files recursively."
    )

    parser.add_argument(
        "--collection", "-c",
        default="default",
        help="Collection name for organizing documents (default: 'default')"
    )

    parser.add_argument(
        "--force", "-f",
        action="store_true",
        help="Force re-processing even if file was previously ingested"
    )

    parser.add_argument(
        "--config",
        default=str(_REPO_ROOT / "config" / "settings.yaml"),
        help="Path to configuration file (default: config/settings.yaml)"
    )

    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose output"
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List files that would be processed without actually processing"
    )

    return parser.parse_args()


def discover_files(path: str, extensions: list[str] | None = None) -> list[Path]:
    """从文件或目录收集待处理文件，extensions 缺省为全部支持格式。"""
    if extensions is None:
        extensions = list(SUPPORTED_EXTENSIONS)
    extensions = [ext.lower() for ext in extensions]

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Path does not exist: {path}")

    if path.is_file():
        if path.suffix.lower() in extensions:
            return [path]
        else:
            raise ValueError(f"Unsupported file type: {path.suffix}. Supported: {extensions}")

    # 目录：递归匹配，扩展名大小写不敏感
    files = sorted(
        candidate
        for candidate in path.rglob("*")
        if candidate.is_file() and candidate.suffix.lower() in extensions
    )

    return files


def print_summary(results: list[PipelineResult], verbose: bool = False) -> None:
    """打印摄取结果汇总，verbose 时逐文件展开。"""
    total = len(results)
    successful = sum(1 for r in results if r.success)
    failed = total - successful

    total_chunks = sum(r.chunk_count for r in results if r.success)
    total_images = sum(r.image_count for r in results if r.success)

    print("\n" + "=" * 60)
    print("INGESTION SUMMARY")
    print("=" * 60)
    print(f"Total files processed: {total}")
    print(f"  [OK] Successful: {successful}")
    print(f"  [FAIL] Failed: {failed}")
    print(f"\nTotal chunks generated: {total_chunks}")
    print(f"Total images processed: {total_images}")

    if verbose and failed > 0:
        print("\nFailed files:")
        for r in results:
            if not r.success:
                print(f"  [FAIL] {r.file_path}: {r.error}")

    if verbose and successful > 0:
        print("\nSuccessful files:")
        for r in results:
            if r.success:
                skipped = r.stages.get("integrity", {}).get("skipped", False)
                status = "[SKIP] skipped" if skipped else f"[OK] {r.chunk_count} chunks"
                print(f"  {status}: {r.file_path}")

    print("=" * 60)


def main() -> int:
    """入口：返回退出码（0=全部成功，1=部分失败，2=全部失败）。"""
    args = parse_args()

    if args.verbose:
        import logging
        logging.getLogger().setLevel(logging.DEBUG)

    print("[*] RAG-MCP-SERVER Ingestion Script")
    print("=" * 60)

    # 加载配置
    try:
        config_path = Path(args.config)
        if not config_path.exists():
            print(f"[FAIL] Configuration file not found: {config_path}")
            return 2

        settings = load_settings(str(config_path))
        print(f"[OK] Configuration loaded from: {config_path}")
    except Exception as e:
        print(f"[FAIL] Failed to load configuration: {e}")
        return 2

    # 发现待处理文件
    try:
        files = discover_files(args.path)
        print(f"[INFO] Found {len(files)} file(s) to process")

        if len(files) == 0:
            print("[WARN] No files found to process")
            return 0

        for f in files:
            print(f"   - {f}")
    except FileNotFoundError as e:
        print(f"[FAIL] {e}")
        return 2
    except ValueError as e:
        print(f"[FAIL] {e}")
        return 2

    if args.dry_run:
        print("\n[INFO] Dry run mode - no files were processed")
        return 0

    print("\n[INFO] Initializing pipeline...")
    print(f"   Collection: {args.collection}")
    print(f"   Force: {args.force}")

    try:
        pipeline = IngestionPipeline(
            settings=settings,
            collection=args.collection,
            force=args.force
        )
    except Exception as e:
        print(f"[FAIL] Failed to initialize pipeline: {e}")
        logger.exception("Pipeline initialization failed")
        return 2

    print("\n[INFO] Processing files...")
    results: list[PipelineResult] = []

    collector = TraceCollector()

    for i, file_path in enumerate(files, 1):
        print(f"\n[{i}/{len(files)}] Processing: {file_path}")

        try:
            trace = TraceContext(trace_type="ingestion")
            trace.metadata["source_path"] = str(file_path)
            result = pipeline.run(str(file_path), trace=trace)
            collector.collect(trace)
            results.append(result)

            if result.success:
                skipped = result.stages.get("integrity", {}).get("skipped", False)
                if skipped:
                    print("   [SKIP] Skipped (already processed)")
                else:
                    print(f"   [OK] Success: {result.chunk_count} chunks, {result.image_count} images")
            else:
                print(f"   [FAIL] Failed: {result.error}")

        except Exception as e:
            logger.exception(f"Unexpected error processing {file_path}")
            results.append(PipelineResult(
                success=False,
                file_path=str(file_path),
                error=str(e)
            ))
            print(f"   [FAIL] Error: {e}")

    print_summary(results, args.verbose)

    successful = sum(1 for r in results if r.success)
    if successful == len(results):
        return 0
    elif successful > 0:
        return 1
    else:
        return 2


if __name__ == "__main__":
    sys.exit(main())
