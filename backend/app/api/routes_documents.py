import shutil
import uuid
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, HTTPException, UploadFile, File
from sqlalchemy import text

from app.api.schemas import DocumentInfo, IngestResponse
from app.core.config import settings
from app.core.db import get_session
from app.core.logging import logger
from app.ingestion.pipeline import ingest_directory, ingest_file

router = APIRouter(tags=["documents"])


@router.post("/documents/ingest", response_model=IngestResponse)
def ingest_upload(files: list[UploadFile] = File(...)) -> IngestResponse:
    """Upload one or more PDFs and ingest them synchronously."""
    Path(settings.RAW_DOCS_DIR).mkdir(parents=True, exist_ok=True)
    doc_ids = []
    for f in files:
        if not f.filename.lower().endswith(".pdf"):
            raise HTTPException(400, f"Unsupported file type: {f.filename}")
        dest = Path(settings.RAW_DOCS_DIR) / f.filename
        with dest.open("wb") as out:
            shutil.copyfileobj(f.file, out)
        try:
            doc_ids.append(ingest_file(str(dest)))
        except Exception as e:
            logger.error("Failed to ingest {}: {}", f.filename, e)

    return IngestResponse(doc_ids=doc_ids, status="completed")


@router.post("/documents/ingest-directory", response_model=IngestResponse)
def ingest_from_directory(background_tasks: BackgroundTasks, directory: str | None = None) -> IngestResponse:
    """Kick off ingestion of all PDFs already mounted at RAW_DOCS_DIR (or a given path), in the background."""
    target_dir = directory or settings.RAW_DOCS_DIR
    background_tasks.add_task(ingest_directory, target_dir)
    return IngestResponse(doc_ids=[], status="started_in_background")


@router.get("/documents", response_model=list[DocumentInfo])
def list_documents() -> list[DocumentInfo]:
    with get_session() as session:
        rows = session.execute(
            text("SELECT doc_id, filename, num_chunks, status, ingested_at FROM document_registry ORDER BY ingested_at DESC")
        ).fetchall()
    return [
        DocumentInfo(
            doc_id=r.doc_id,
            filename=r.filename,
            num_chunks=r.num_chunks,
            status=r.status,
            ingested_at=str(r.ingested_at),
        )
        for r in rows
    ]


@router.delete("/documents/{doc_id}")
def delete_document(doc_id: str) -> dict:
    with get_session() as session:
        session.execute(text("DELETE FROM document_registry WHERE doc_id = :id"), {"id": doc_id})
        # LlamaIndex's PGVectorStore prefixes the configured table name with
        # "data_" internally (verified: our "document_chunks" setting became
        # the real table "data_document_chunks").
        session.execute(text(f"DELETE FROM data_{settings.PGVECTOR_TABLE} WHERE metadata_->>'doc_id' = :id"), {"id": doc_id})
    return {"status": "deleted", "doc_id": doc_id}