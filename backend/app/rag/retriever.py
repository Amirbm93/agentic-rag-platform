"""
Retrieval workflow used by the CrewAI Retriever agent.

Steps:
  1. Hybrid retrieval (dense + sparse) from PGVector via LlamaIndex, top-K.
  2. Re-ranking down to top-N using an LLM-based relevance re-ranker
     (avoids needing an extra cross-encoder model/dependency; swap in
     `llama_index.postprocessor.cohere_rerank` or a local cross-encoder if
     you have API access / GPU headroom).
  3. Package results with citation metadata (filename, page, chunk id).
"""
from dataclasses import dataclass

from llama_index.core.postprocessor import LLMRerank
from llama_index.core.vector_stores.types import VectorStoreQueryMode

from app.core.config import settings
from app.core.logging import logger
from app.rag.vector_store import get_index


@dataclass
class RetrievedChunk:
    node_id: str
    text: str
    score: float
    filename: str
    page_label: str | None
    doc_id: str


def retrieve(query: str, top_k: int | None = None, top_n: int | None = None) -> list[RetrievedChunk]:
    top_k = top_k or settings.RETRIEVAL_TOP_K
    top_n = top_n or settings.RERANK_TOP_N

    index = get_index()
    retriever = index.as_retriever(
        similarity_top_k=top_k,
        vector_store_query_mode=VectorStoreQueryMode.HYBRID,
    )
    nodes = retriever.retrieve(query)
    logger.info("Retrieved {} candidate chunks for query", len(nodes))

    if settings.USE_RERANKER and nodes:
        reranker = LLMRerank(top_n=top_n)
        nodes = reranker.postprocess_nodes(nodes, query_str=query)
        logger.info("Reranked down to {} chunks", len(nodes))
    else:
        nodes = nodes[:top_n]

    results = []
    for n in nodes:
        meta = n.node.metadata
        results.append(
            RetrievedChunk(
                node_id=n.node.node_id,
                # Use raw_text (uncontextualized) for display/citation; the
                # contextualized text was only needed for embedding quality.
                text=meta.get("raw_text", n.node.get_content()),
                score=n.score or 0.0,
                filename=meta.get("filename", "unknown"),
                page_label=meta.get("page_label"),
                doc_id=meta.get("doc_id", "unknown"),
            )
        )
    return results
