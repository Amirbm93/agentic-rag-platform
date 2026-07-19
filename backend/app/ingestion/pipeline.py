"""
Orchestrates the full ingestion workflow:
  raw PDF -> Docling preprocessing -> contextual chunking -> LlamaIndex nodes
  -> embed via Ollama -> upsert into PGVector -> record in document_registry.
"""
import uuid
from pathlib import Path

from llama_index.core.schema import TextNode
from sqlalchemy import text

from app.core.db import get_session
from app.core.logging import logger
from app.ingestion.chunker import ContextualChunker
from app.ingestion.docling_preprocessor import DoclingPreprocessor
from app.rag.vector_store import upsert_nodes


def _register_document(doc_id: str, filename: str, source_path: str, num_chunks: int, status: str) -> None:
    with get_session() as session:
        session.execute(
            text(
                """
                INSERT INTO document_registry (doc_id, filename, source_path, num_chunks, status)
                VALUES (:doc_id, :filename, :source_path, :num_chunks, :status)
                ON CONFLICT (doc_id) DO UPDATE SET
                    num_chunks = :num_chunks, status = :status, ingested_at = now()
                """
            ),
            {
                "doc_id": doc_id,
                "filename": filename,
                "source_path": source_path,
                "num_chunks": num_chunks,
                "status": status,
            },
        )


def ingest_file(file_path: str) -> str:
    """Ingest a single file end-to-end. Returns the doc_id."""
    path = Path(file_path)
    doc_id = path.stem.lower().replace(" ", "_")

    preprocessor = DoclingPreprocessor()
    chunker = ContextualChunker()

    try:
        processed = preprocessor.process(str(path), doc_id)
        chunks = chunker.chunk_document(processed)

        nodes = [
            TextNode(
                id_=chunk.node_id,
                text=chunk.contextualized_text,
                metadata={
                    "doc_id": chunk.doc_id,
                    "filename": chunk.filename,
                    "page_label": chunk.page_hint,
                    "chunk_index": chunk.chunk_index,
                    "raw_text": chunk.raw_text,  # used for citation display
                },
                excluded_llm_metadata_keys=["raw_text", "doc_id", "chunk_index"],
                excluded_embed_metadata_keys=["raw_text", "doc_id", "chunk_index", "filename", "page_label"],
            )
            for chunk in chunks
        ]

        upsert_nodes(nodes)
        _register_document(doc_id, path.name, str(path), len(nodes), status="completed")
        logger.info("Ingestion complete for {} ({} chunks)", path.name, len(nodes))
        return doc_id

    except Exception as e:
        logger.exception("Ingestion failed for {}", path.name)
        _register_document(doc_id, path.name, str(path), 0, status="failed")
        raise


def ingest_directory(directory: str) -> list[str]:
    doc_ids = []
    for path in sorted(Path(directory).glob("*.pdf")):
        try:
            doc_ids.append(ingest_file(str(path)))
        except Exception:
            continue
    return doc_ids
