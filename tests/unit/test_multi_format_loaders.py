"""Unit tests for TXT/Markdown/DOCX loaders and loader selection."""

from types import SimpleNamespace

import pytest

from src.core.types import Document
from src.libs.loader.docx_loader import DocxLoader
from src.libs.loader.loader_factory import SUPPORTED_EXTENSIONS, LoaderFactory
from src.libs.loader.markdown_loader import MarkdownLoader
from src.libs.loader.pdf_loader import PdfLoader
from src.libs.loader.text_loader import TextLoader


class TestTextLoader:
    def test_load_txt_document(self, tmp_path):
        path = tmp_path / "notes.txt"
        path.write_text("Project Notes\n\nPlain text content.", encoding="utf-8")

        doc = TextLoader().load(path)

        assert isinstance(doc, Document)
        assert doc.id.startswith("doc_")
        assert doc.text == "Project Notes\n\nPlain text content."
        assert doc.metadata["source_path"] == str(path.resolve())
        assert doc.metadata["doc_type"] == "txt"
        assert doc.metadata["title"] == "Project Notes"
        assert "doc_hash" in doc.metadata

    def test_rejects_non_txt(self, tmp_path):
        path = tmp_path / "notes.md"
        path.write_text("# Notes", encoding="utf-8")

        with pytest.raises(ValueError, match="not a TXT"):
            TextLoader().load(path)


class TestMarkdownLoader:
    def test_load_markdown_document(self, tmp_path):
        path = tmp_path / "guide.md"
        path.write_text("# Guide\n\nMarkdown content.", encoding="utf-8")

        doc = MarkdownLoader().load(path)

        assert isinstance(doc, Document)
        assert doc.text.startswith("# Guide")
        assert doc.metadata["source_path"] == str(path.resolve())
        assert doc.metadata["doc_type"] == "md"
        assert doc.metadata["title"] == "Guide"
        assert "doc_hash" in doc.metadata

    def test_supports_markdown_extension(self, tmp_path):
        path = tmp_path / "guide.markdown"
        path.write_text("# Guide\n\nMarkdown content.", encoding="utf-8")

        doc = MarkdownLoader().load(path)

        assert doc.metadata["doc_type"] == "md"
        assert doc.metadata["title"] == "Guide"

    def test_rejects_non_markdown(self, tmp_path):
        path = tmp_path / "guide.txt"
        path.write_text("Guide", encoding="utf-8")

        with pytest.raises(ValueError, match="not a Markdown"):
            MarkdownLoader().load(path)


class TestDocxLoader:
    def test_load_docx_with_markitdown(self, tmp_path, monkeypatch):
        path = tmp_path / "report.docx"
        path.write_bytes(b"fake docx content")

        class FakeMarkItDown:
            def convert(self, file_path):
                assert file_path == str(path.resolve())
                return SimpleNamespace(text_content="# DOCX Report\n\nConverted markdown.")

        monkeypatch.setattr("src.libs.loader.docx_loader.MarkItDown", FakeMarkItDown)
        monkeypatch.setattr("src.libs.loader.docx_loader.MARKITDOWN_AVAILABLE", True)

        doc = DocxLoader().load(path)

        assert isinstance(doc, Document)
        assert doc.text == "# DOCX Report\n\nConverted markdown."
        assert doc.metadata["source_path"] == str(path.resolve())
        assert doc.metadata["doc_type"] == "docx"
        assert doc.metadata["title"] == "DOCX Report"
        assert "doc_hash" in doc.metadata

    def test_rejects_non_docx(self, tmp_path, monkeypatch):
        path = tmp_path / "report.txt"
        path.write_text("text", encoding="utf-8")

        monkeypatch.setattr("src.libs.loader.docx_loader.MARKITDOWN_AVAILABLE", True)

        with pytest.raises(ValueError, match="not a DOCX"):
            DocxLoader().load(path)


class TestLoaderFactory:
    @pytest.mark.parametrize(
        ("filename", "loader_type"),
        [
            ("file.pdf", PdfLoader),
            ("file.txt", TextLoader),
            ("file.md", MarkdownLoader),
            ("file.markdown", MarkdownLoader),
            ("file.docx", DocxLoader),
        ],
    )
    def test_create_by_extension(self, filename, loader_type, monkeypatch):
        if loader_type is DocxLoader:
            monkeypatch.setattr("src.libs.loader.docx_loader.MARKITDOWN_AVAILABLE", True)

            class FakeMarkItDown:
                pass

            monkeypatch.setattr("src.libs.loader.docx_loader.MarkItDown", FakeMarkItDown)

        loader = LoaderFactory.create(
            filename,
            extract_images=False,
            image_storage_dir="data/images/test",
        )

        assert isinstance(loader, loader_type)

    def test_rejects_unsupported_extension(self):
        with pytest.raises(ValueError, match="Unsupported file type"):
            LoaderFactory.create("archive.zip")

    def test_supported_extensions_contract(self):
        assert SUPPORTED_EXTENSIONS == (".pdf", ".txt", ".md", ".markdown", ".docx")
