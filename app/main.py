"""FastAPI routes for PDF uploads, questions, and document management."""

import logging
from functools import lru_cache
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from app.config import get_settings
from app.logging_config import configure_logging
from app.rag import RagService

configure_logging()
logger = logging.getLogger(__name__)
app = FastAPI(title="Document Q&A with Citations", version="1.0.0")


@lru_cache
def get_rag_service() -> RagService:
    """Create one service per API process so Chroma is reused between requests."""
    return RagService()


class QuestionRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default_factory=lambda: get_settings().default_top_k, ge=1, le=10)


@app.get("/health")
def health() -> dict[str, str]:
    """Check that the API process is responsive without requiring an API key."""
    return {"status": "ok"}


@app.post("/documents")
async def upload_documents(
    files: list[UploadFile] = File(...),
    chunk_size: int = Query(
        default_factory=lambda: get_settings().default_chunk_size,
        ge=100,
        le=4000,
    ),
    chunk_overlap: int = Query(
        default_factory=lambda: get_settings().default_chunk_overlap,
        ge=0,
        le=3999,
    ),
) -> dict[str, list[dict[str, Any]]]:
    """Index multiple PDFs and report success or failure for each file."""
    if chunk_overlap >= chunk_size:
        raise HTTPException(
            status_code=400,
            detail="Chunk overlap must be smaller than chunk size.",
        )

    results: list[dict[str, Any]] = []
    service = get_rag_service()
    max_bytes = get_settings().max_upload_mb * 1024 * 1024
    for uploaded_file in files:
        filename = uploaded_file.filename or ""
        try:
            if not filename.lower().endswith(".pdf"):
                raise ValueError("Only PDF files can be uploaded.")
            content = await uploaded_file.read(max_bytes + 1)
            if len(content) > max_bytes:
                raise ValueError(
                    f"The PDF exceeds the {get_settings().max_upload_mb} MB upload limit."
                )
            results.append(
                {
                    "ok": True,
                    **service.ingest_pdf(filename, content, chunk_size, chunk_overlap),
                }
            )
        except ValueError as error:
            results.append({"ok": False, "filename": filename, "error": str(error)})
        except RuntimeError as error:
            logger.error("Could not index uploaded file %s: %s", filename, error)
            results.append({"ok": False, "filename": filename, "error": str(error)})
        except Exception:
            logger.exception("Could not index uploaded file %s", filename)
            results.append(
                {
                    "ok": False,
                    "filename": filename,
                    "error": "Indexing failed. Check the API logs for details.",
                }
            )
        finally:
            await uploaded_file.close()
    return {"results": results}


@app.get("/documents")
def list_documents() -> dict[str, list[dict[str, Any]]]:
    """List indexed PDFs and their page and chunk counts."""
    try:
        return {"documents": get_rag_service().list_documents()}
    except Exception as error:
        logger.exception("Could not list indexed documents")
        raise HTTPException(status_code=500, detail="Could not list documents.") from error


@app.delete("/documents/{document_id}")
def delete_document(document_id: str) -> dict[str, str]:
    """Delete an indexed PDF and all its chunks."""
    try:
        deleted = get_rag_service().delete_document(document_id)
    except Exception as error:
        logger.exception("Could not delete document_id=%s", document_id)
        raise HTTPException(status_code=500, detail="Could not delete document.") from error
    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"status": "deleted"}


@app.post("/ask")
def ask_question(request: QuestionRequest) -> dict[str, Any]:
    """Return a grounded answer, citations, retrieved chunks, and timing data."""
    try:
        return get_rag_service().answer_question(request.question, request.top_k)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except RuntimeError as error:
        logger.error("Question answering is not configured: %s", error)
        raise HTTPException(status_code=503, detail=str(error)) from error
    except Exception as error:
        logger.exception("Could not answer question")
        raise HTTPException(status_code=502, detail="Question answering failed.") from error
