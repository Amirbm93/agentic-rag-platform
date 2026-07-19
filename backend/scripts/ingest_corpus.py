"""
CLI: python -m scripts.ingest_corpus /path/to/pdf/folder

Bulk-ingest all PDFs in a directory (e.g. after downloading the assignment's
shared Google Drive folder locally into ./data/raw).
"""
import sys

from app.core.db import init_app_tables
from app.core.logging import logger
from app.ingestion.pipeline import ingest_directory


def main() -> None:
    if len(sys.argv) != 2:
        print("Usage: python -m scripts.ingest_corpus <directory>")
        sys.exit(1)

    directory = sys.argv[1]
    init_app_tables()
    doc_ids = ingest_directory(directory)
    logger.info("Ingested {} documents: {}", len(doc_ids), doc_ids)


if __name__ == "__main__":
    main()
