"""
Document preprocessing using Docling.

Docling parses PDFs (and other formats) into a structured `DoclingDocument`
that preserves layout: headings, tables, lists, reading order. We export to
Markdown so downstream chunking can use heading-aware splitting, and we keep
per-element provenance (page numbers) for citation metadata.
"""
from dataclasses import dataclass
from pathlib import Path

from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions

from app.core.config import settings
from app.core.logging import logger


@dataclass
class ProcessedDocument:
    doc_id: str
    filename: str
    source_path: str
    markdown: str
    page_count: int


class DoclingPreprocessor:
    """Thin wrapper around Docling's DocumentConverter.

    OCR is disabled by default (see settings.DOCLING_ENABLE_OCR) since it
    pulls in EasyOCR + torch, which is significant extra memory/CPU for
    documents that already have an embedded text layer (the common case for
    invoices, reports, contracts, etc. produced digitally rather than
    scanned). Table structure recognition stays on since it's much lighter
    and matters for tabular documents like invoices.
    """

    def __init__(self):
        pipeline_options = PdfPipelineOptions()
        pipeline_options.do_ocr = settings.DOCLING_ENABLE_OCR
        pipeline_options.do_table_structure = True

        self._converter = DocumentConverter(
            allowed_formats=[InputFormat.PDF, InputFormat.DOCX, InputFormat.HTML],
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options),
            },
        )

    def process(self, file_path: str, doc_id: str) -> ProcessedDocument:
        path = Path(file_path)
        logger.info("Docling: converting {}", path.name)

        result = self._converter.convert(str(path))
        markdown = result.document.export_to_markdown()
        page_count = len(result.document.pages) if result.document.pages else 0

        return ProcessedDocument(
            doc_id=doc_id,
            filename=path.name,
            source_path=str(path),
            markdown=markdown,
            page_count=page_count,
        )

    def process_directory(self, directory: str) -> list[ProcessedDocument]:
        docs = []
        for path in sorted(Path(directory).glob("*.pdf")):
            doc_id = path.stem.lower().replace(" ", "_")
            try:
                docs.append(self.process(str(path), doc_id))
            except Exception as e:
                logger.error("Docling failed on {}: {}", path.name, e)
        return docs