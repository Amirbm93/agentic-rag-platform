"""
Fast-path RAG: retrieval + a single LLM completion, with no multi-agent
reasoning loop. This exists purely as a lightweight fallback for testing on
constrained hardware (e.g. CPU-only, limited RAM) where CrewAI's 3-agent
sequential pipeline (each agent doing its own multi-step Thought/Action
reasoning) can take many minutes per question.

The full multi-agent CrewAI implementation in app/agents/crew.py remains the
primary, intended architecture (Retriever -> Synthesizer -> Verifier agents)
and is what should be used/demonstrated on adequate hardware. This module is
an alternate, much cheaper code path: one retrieval call + one direct LLM
call, so the end-to-end system can still be exercised quickly here.
"""
from llama_index.llms.ollama import Ollama

from app.core.config import settings
from app.core.logging import logger
from app.rag.memory import format_history_for_prompt
from app.rag.retriever import retrieve

FAST_PROMPT_TEMPLATE = """You are a precise assistant answering questions about a document using ONLY the context provided below. If the context doesn't contain the answer, say so explicitly.

Conversation history:
{history}

Retrieved context:
{context}

User question: {question}

Answer clearly and cite the source (filename, page) for each fact you use."""


def run_fast_rag(question: str, history: list[dict]) -> str:
    llm = Ollama(
        model=settings.OLLAMA_LLM_MODEL,
        base_url=settings.OLLAMA_BASE_URL,
        request_timeout=settings.OLLAMA_REQUEST_TIMEOUT,
        temperature=0.1,
    )

    chunks = retrieve(question)
    if not chunks:
        context = "(no relevant chunks found in the knowledge base)"
    else:
        context = "\n\n---\n\n".join(
            f"[{c.filename}" + (f", p.{c.page_label}" if c.page_label else "") + f"]\n{c.text}"
            for c in chunks
        )

    prompt = FAST_PROMPT_TEMPLATE.format(
        history=format_history_for_prompt(history),
        context=context,
        question=question,
    )

    logger.info("Fast RAG: calling LLM with {} retrieved chunks", len(chunks))
    response = llm.complete(prompt)
    return str(response).strip()
