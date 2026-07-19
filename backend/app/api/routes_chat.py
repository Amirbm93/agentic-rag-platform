import uuid

from fastapi import APIRouter, HTTPException

from app.agents.crew import run_agentic_rag
from app.agents.fast_rag import run_fast_rag
from app.api.schemas import ChatRequest, ChatResponse, Citation
from app.core.config import settings
from app.core.logging import logger
from app.rag.memory import add_message, get_history
from app.rag.retriever import retrieve

router = APIRouter(tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    session_id = req.session_id or uuid.uuid4()
    history = get_history(session_id)

    try:
        if settings.USE_FAST_RAG_MODE:
            logger.info("Using fast RAG mode (single LLM call, no CrewAI agents)")
            answer = run_fast_rag(req.message, history)
        else:
            answer = run_agentic_rag(req.message, history)
    except Exception as e:
        logger.exception("RAG pipeline failed")
        raise HTTPException(status_code=500, detail=f"Pipeline error: {e}")

    # Citations are derived from a lightweight direct retrieval pass so the
    # API can return structured citation objects even though the crew's
    # final text answer only embeds them as [filename, page] strings.
    chunks = retrieve(req.message)
    citations = [
        Citation(filename=c.filename, page_label=c.page_label, node_id=c.node_id)
        for c in chunks
    ]

    add_message(session_id, "user", req.message)
    add_message(session_id, "assistant", answer, citations=[c.model_dump() for c in citations])

    return ChatResponse(session_id=session_id, answer=answer, citations=citations)