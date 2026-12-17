"""Offline tests for PDF extraction and page-aware chunking."""

import pytest

from app.pdf_processing import extract_pdf_pages, safe_filename, split_pages

fitz = pytest.importorskip("fitz")


def make_two_page_pdf() -> bytes:
    """Create a small in-memory PDF for deterministic extraction tests."""
    pdf = fitz.open()
    for text in ("First page fact.", "Second page fact."):
        page = pdf.new_page()
        page.insert_text((72, 72), text)
    return pdf.tobytes()


def test_extract_pdf_pages_keeps_one_based_page_metadata() -> None:
    pages = extract_pdf_pages(make_two_page_pdf(), "handbook.pdf")

    assert [page.metadata["page_number"] for page in pages] == [1, 2]
    assert [page.metadata["filename"] for page in pages] == [
        "handbook.pdf",
        "handbook.pdf",
    ]
    assert "First page fact." in pages[0].page_content


def test_split_pages_preserves_each_source_page() -> None:
    pages = extract_pdf_pages(make_two_page_pdf(), "handbook.pdf")

    chunks = split_pages(pages, chunk_size=100, chunk_overlap=10, document_id="doc-1")

    assert [chunk.metadata["page_number"] for chunk in chunks] == [1, 2]
    assert {chunk.metadata["document_id"] for chunk in chunks} == {"doc-1"}
    assert [chunk.metadata["chunk_index"] for chunk in chunks] == [0, 1]


def test_split_pages_rejects_overlap_equal_to_chunk_size() -> None:
    with pytest.raises(ValueError, match="smaller than chunk size"):
        split_pages([], chunk_size=100, chunk_overlap=100)


def test_scanned_or_empty_pdf_is_reported_as_unsupported() -> None:
    pdf = fitz.open()
    pdf.new_page()

    with pytest.raises(ValueError, match="No selectable text"):
        extract_pdf_pages(pdf.tobytes(), "blank.pdf")


def test_safe_filename_discards_uploaded_directory_components() -> None:
    assert safe_filename(r"C:\private\folder\report.pdf") == "report.pdf"
