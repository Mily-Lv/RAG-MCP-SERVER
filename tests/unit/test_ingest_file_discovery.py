"""Unit tests for ingestion script file discovery."""

from scripts.ingest import discover_files


def test_discover_files_includes_supported_formats(tmp_path):
    supported = [
        tmp_path / "a.pdf",
        tmp_path / "upper.PDF",
        tmp_path / "b.txt",
        tmp_path / "c.md",
        tmp_path / "d.markdown",
        tmp_path / "e.docx",
    ]
    ignored = tmp_path / "ignored.zip"

    for path in supported:
        path.write_text("content", encoding="utf-8")
    ignored.write_text("content", encoding="utf-8")

    found = discover_files(str(tmp_path))

    assert found == sorted(supported)


def test_discover_single_supported_file(tmp_path):
    path = tmp_path / "notes.md"
    path.write_text("# Notes", encoding="utf-8")

    assert discover_files(str(path)) == [path]


def test_discover_single_unsupported_file(tmp_path):
    path = tmp_path / "archive.zip"
    path.write_text("content", encoding="utf-8")

    try:
        discover_files(str(path))
    except ValueError as exc:
        assert "Unsupported file type" in str(exc)
        assert ".docx" in str(exc)
    else:
        raise AssertionError("Expected ValueError")
