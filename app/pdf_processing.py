"""PDF text extraction and page-aware chunking."""

from pathlib import PurePosixPath
from uuid import uuid4

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def safe_filename(filename: str) -> str:
    """Keep only a simple filename so uploaded paths are never stored as paths."""
    normalized = filename.replace("\\", "/").strip()
    name = PurePosixPath(normalized).name
    if not name or name in {".", ".."}:
        raise ValueError("The uploaded file must have a filename.")
    return name


def extract_pdf_pages(pdf_bytes: bytes, filename: str) -> list[Document]:
    """Extract each non-empty PDF page as a document with its original page number."""
    import fitz

    try:
        with fitz.open(stream=pdf_bytes, filetype="pdf") as pdf:
            pages = [
                Document(
                    page_content=text,
                    metadata={"filename": safe_filename(filename), "page_number": page_index},
                )
                for page_index, page in enumerate(pdf, start=1)
                if (text := page.get_text("text").strip())
            ]
    except (fitz.FileDataError, RuntimeError) as error:
        raise ValueError("This file is not a readable PDF.") from error

    if not pages:
        raise ValueError(
            "No selectable text was found in this PDF. Scanned PDFs need OCR first."
        )
    return pages


def split_pages(
    pages: list[Document],
    chunk_size: int,
    chunk_overlap: int,
    document_id: str | None = None,
) -> list[Document]:
    """Split page text while copying filename and page metadata to every chunk."""
    if chunk_size < 100:
        raise ValueError("Chunk size must be at least 100 characters.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("Chunk overlap must be at least 0 and smaller than chunk size.")

    file_id = document_id or str(uuid4())
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
    )
    chunks = splitter.split_documents(pages)
    for chunk_index, chunk in enumerate(chunks):
        chunk.metadata["document_id"] = file_id
        chunk.metadata["chunk_index"] = chunk_index
    return chunks
