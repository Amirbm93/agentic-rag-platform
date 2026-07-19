"""
Chunking + Contextual Retrieval (Anthropic-style).

1. Split each document's markdown into heading-aware chunks via LlamaIndex's
   MarkdownNodeParser, then further cap size with a SentenceSplitter.
2. For each chunk, ask a small/fast LLM (via Ollama) to produce a short
   "context" sentence situating the chunk within the whole document
   (https://www.anthropic.com/news/contextual-retrieval). This context string
   is PREPENDED to the chunk text before embedding, which is what actually
   gets vectorized and indexed. The original (uncontextualized) text is kept
   in metadata for citation/display purposes.
"""
from dataclasses import dataclass

from llama_index.core.node_parser import MarkdownNodeParser, SentenceSplitter
from llama_index.core.schema import Document as LIDocument, TextNode
from llama_index.llms.ollama import Ollama

from app.core.config import settings
from app.core.logging import logger
from app.ingestion.docling_preprocessor import ProcessedDocument

CONTEXT_PROMPT_TEMPLATE = """\
<document>
{doc_excerpt}
</document>
Here is a chunk from the document above:
<chunk>
{chunk_text}
</chunk>
In 1-2 sentences, describe what this chunk is about and how it fits within \
the overall document, so it can be understood correctly when retrieved in \
isolation. Answer with only the context sentence(s), nothing else."""

# Max characters of the full document to give the LLM as surrounding context.
# Keeps prompts cheap while still giving useful situating information.
MAX_DOC_EXCERPT_CHARS = 6000


@dataclass
class ContextualChunk:
    node_id: str
    doc_id: str
    filename: str
    page_hint: int | None
    raw_text: str
    contextualized_text: str
    chunk_index: int


class ContextualChunker:
    def __init__(self):
        self._md_parser = MarkdownNodeParser()
        self._sentence_splitter = SentenceSplitter(
            chunk_size=settings.CHUNK_SIZE, chunk_overlap=settings.CHUNK_OVERLAP
        )
        self._context_llm = (
            Ollama(
                model=settings.OLLAMA_CONTEXT_MODEL,
                base_url=settings.OLLAMA_BASE_URL,
                request_timeout=settings.OLLAMA_REQUEST_TIMEOUT,
                temperature=0.0,
            )
            if settings.ENABLE_CONTEXTUAL_CHUNKING
            else None
        )

    def _generate_context(self, doc_excerpt: str, chunk_text: str) -> str:
        if not settings.ENABLE_CONTEXTUAL_CHUNKING:
            return ""
        prompt = CONTEXT_PROMPT_TEMPLATE.format(
            doc_excerpt=doc_excerpt[:MAX_DOC_EXCERPT_CHARS], chunk_text=chunk_text
        )
        try:
            response = self._context_llm.complete(prompt)
            return str(response).strip()
        except Exception as e:
            logger.warning("Context generation failed, falling back to empty: {}", e)
            return ""

    def chunk_document(self, processed: ProcessedDocument) -> list[ContextualChunk]:
        li_doc = LIDocument(text=processed.markdown, doc_id=processed.doc_id)

        # Heading-aware split first, then enforce max chunk size.
        md_nodes = self._md_parser.get_nodes_from_documents([li_doc])
        final_nodes: list[TextNode] = self._sentence_splitter.get_nodes_from_documents(
            md_nodes
        )

        chunks: list[ContextualChunk] = []
        for idx, node in enumerate(final_nodes):
            raw_text = node.get_content()
            context = self._generate_context(processed.markdown, raw_text)
            contextualized = f"{context}\n\n{raw_text}" if context else raw_text

            chunks.append(
                ContextualChunk(
                    node_id=f"{processed.doc_id}-{idx}",
                    doc_id=processed.doc_id,
                    filename=processed.filename,
                    page_hint=node.metadata.get("page_label"),
                    raw_text=raw_text,
                    contextualized_text=contextualized,
                    chunk_index=idx,
                )
            )
        logger.info(
            "Chunked {} -> {} contextualized chunks", processed.filename, len(chunks)
        )
        return chunks