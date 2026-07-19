"""
Minimal OpenAI-compatible surface so OpenWebUI can add this backend as a
custom "OpenAI API" connection (Settings -> Connections -> OpenAI API,
base URL = http://backend:8000/api/v1).

We derive a stable session_id from the `user` field OpenWebUI sends (falls
back to a hash of the first user message) so conversation memory persists
across turns of the same OpenWebUI chat.
"""
import hashlib
import time
import uuid

from fastapi import APIRouter

from app.agents.crew import run_agentic_rag
from app.agents.fast_rag import run_fast_rag
from app.api.schemas import (
    OpenAIChatCompletionRequest,
    OpenAIChatCompletionResponse,
    OpenAIChatMessage,
    OpenAIChoice,
    OpenAIModel,
    OpenAIModelList,
)
from app.core.config import settings
from app.rag.memory import add_message, get_history

router = APIRouter(tags=["openai-compat"])


def _derive_session_id(req: OpenAIChatCompletionRequest) -> uuid.UUID:
    seed = req.user or (req.messages[0].content if req.messages else "default")
    return uuid.UUID(hashlib.md5(seed.encode()).hexdigest())


@router.get("/models", response_model=OpenAIModelList)
def list_models() -> OpenAIModelList:
    return OpenAIModelList(data=[OpenAIModel(id="agentic-rag")])


@router.post("/chat/completions", response_model=OpenAIChatCompletionResponse)
def chat_completions(req: OpenAIChatCompletionRequest) -> OpenAIChatCompletionResponse:
    session_id = _derive_session_id(req)
    user_messages = [m for m in req.messages if m.role == "user"]
    question = user_messages[-1].content if user_messages else ""

    history = get_history(session_id)
    if settings.USE_FAST_RAG_MODE:
        answer = run_fast_rag(question, history)
    else:
        answer = run_agentic_rag(question, history)

    add_message(session_id, "user", question)
    add_message(session_id, "assistant", answer)

    return OpenAIChatCompletionResponse(
        id=f"chatcmpl-{uuid.uuid4().hex[:12]}",
        model=req.model,
        choices=[
            OpenAIChoice(message=OpenAIChatMessage(role="assistant", content=answer))
        ],
    )