"""
Wires up OpenTelemetry tracing to Arize Phoenix for every inference call made
by LlamaIndex and CrewAI. Import `setup_tracing()` once at app startup.
"""
from openinference.instrumentation.llama_index import LlamaIndexInstrumentor
from openinference.instrumentation.crewai import CrewAIInstrumentor
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource

from app.core.config import settings
from app.core.logging import logger

_tracer_provider: TracerProvider | None = None


def setup_tracing() -> TracerProvider:
    """Idempotently configure the global tracer provider pointed at Phoenix,
    then instrument LlamaIndex and CrewAI so every LLM/embedding/retriever
    call is auto-traced."""
    global _tracer_provider
    if _tracer_provider is not None:
        return _tracer_provider

    resource = Resource.create({"service.name": settings.PHOENIX_PROJECT_NAME})
    provider = TracerProvider(resource=resource)
    exporter = OTLPSpanExporter(
        endpoint=f"{settings.PHOENIX_COLLECTOR_ENDPOINT}/v1/traces"
    )
    provider.add_span_processor(BatchSpanProcessor(exporter))

    LlamaIndexInstrumentor().instrument(tracer_provider=provider)
    CrewAIInstrumentor().instrument(tracer_provider=provider)

    _tracer_provider = provider
    logger.info(
        "Phoenix tracing enabled -> {}",
        settings.PHOENIX_COLLECTOR_ENDPOINT,
    )
    return provider
