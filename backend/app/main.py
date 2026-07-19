from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api import routes_chat, routes_documents, routes_health, routes_openai_compat
from app.core.config import settings
from app.core.db import init_app_tables
from app.core.logging import logger
from app.core.tracing import setup_tracing
from app.prompts.registry import initialize_prompts


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting {}", settings.APP_NAME)
    init_app_tables()
    setup_tracing()
    initialize_prompts()
    yield
    logger.info("Shutting down {}", settings.APP_NAME)


app = FastAPI(
    title="Agentic RAG Backend",
    description=(
        "Contextual Agentic RAG system: Docling ingestion, LlamaIndex + "
        "PGVector retrieval, CrewAI multi-agent orchestration, Arize Phoenix "
        "observability/PromptOps, RAGAs evaluation. Exposes both a native "
        "REST API and an OpenAI-compatible surface for OpenWebUI."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(routes_health.router, prefix=settings.API_V1_PREFIX)
app.include_router(routes_chat.router, prefix=settings.API_V1_PREFIX)
app.include_router(routes_documents.router, prefix=settings.API_V1_PREFIX)
app.include_router(routes_openai_compat.router, prefix=settings.API_V1_PREFIX)
