import time
import uuid
from typing import Literal, Optional

from pydantic import BaseModel, Field


# --- Native API schemas ---

class ChatRequest(BaseModel):
    session_id: Optional[uuid.UUID] = Field(default=None, description="Existing session id, or omit to start a new one")
    message: str


class Citation(BaseModel):
    filename: str
    page_label: str | None = None
    node_id: str


class ChatResponse(BaseModel):
    session_id: uuid.UUID
    answer: str
    citations: list[Citation] = []


class IngestResponse(BaseModel):
    doc_ids: list[str]
    status: str


class DocumentInfo(BaseModel):
    doc_id: str
    filename: str
    num_chunks: int
    status: str
    ingested_at: str


# --- OpenAI-compatible schemas (for OpenWebUI) ---

class OpenAIChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class OpenAIChatCompletionRequest(BaseModel):
    model: str = "agentic-rag"
    messages: list[OpenAIChatMessage]
    stream: bool = False
    # session id can be smuggled via a metadata field OpenWebUI passes through;
    # if absent, we derive one from a hash of the conversation for continuity.
    user: str | None = None


class OpenAIChoice(BaseModel):
    index: int = 0
    message: OpenAIChatMessage
    finish_reason: str = "stop"


class OpenAIChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[OpenAIChoice]


class OpenAIModel(BaseModel):
    id: str
    object: str = "model"
    owned_by: str = "agentic-rag"


class OpenAIModelList(BaseModel):
    object: str = "list"
    data: list[OpenAIModel]
