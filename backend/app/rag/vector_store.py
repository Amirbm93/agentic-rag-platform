"""
PGVector vector store configuration for LlamaIndex, plus the Ollama embedding
model used to vectorize contextualized chunks.
"""
from llama_index.core import VectorStoreIndex, StorageContext, Settings as LISettings
from llama_index.core.schema import TextNode
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.vector_stores.postgres import PGVectorStore

from app.core.config import settings
from app.core.logging import logger


def configure_global_llamaindex_settings() -> None:
    """Set the default LLM/embedding model LlamaIndex will use everywhere,
    unless explicitly overridden per-call."""
    LISettings.llm = Ollama(
        model=settings.OLLAMA_LLM_MODEL,
        base_url=settings.OLLAMA_BASE_URL,
        request_timeout=settings.OLLAMA_REQUEST_TIMEOUT,
    )
    LISettings.embed_model = OllamaEmbedding(
        model_name=settings.OLLAMA_EMBED_MODEL,
        base_url=settings.OLLAMA_BASE_URL,
    )


def get_vector_store() -> PGVectorStore:
    return PGVectorStore.from_params(
        database=settings.POSTGRES_DB,
        host=settings.POSTGRES_HOST,
        password=settings.POSTGRES_PASSWORD,
        port=settings.POSTGRES_PORT,
        user=settings.POSTGRES_USER,
        table_name=settings.PGVECTOR_TABLE,
        embed_dim=settings.PGVECTOR_EMBED_DIM,
        hybrid_search=True,  # enables sparse+dense hybrid retrieval
        text_search_config="english",
    )


def get_index() -> VectorStoreIndex:
    """Load (or lazily create) the VectorStoreIndex bound to PGVector."""
    configure_global_llamaindex_settings()
    vector_store = get_vector_store()
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    return VectorStoreIndex.from_vector_store(
        vector_store=vector_store, storage_context=storage_context
    )


def upsert_nodes(nodes: list[TextNode]) -> None:
    """Embed + write a batch of nodes into the PGVector-backed index."""
    configure_global_llamaindex_settings()
    vector_store = get_vector_store()
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    VectorStoreIndex(
        nodes=nodes, storage_context=storage_context, show_progress=True
    )
    logger.info("Upserted {} nodes into PGVector table '{}'", len(nodes), settings.PGVECTOR_TABLE)
