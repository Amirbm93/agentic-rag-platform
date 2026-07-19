"""
PromptOps via Arize Phoenix.

Phoenix's Prompt Hub lets us version and manage prompt templates outside of
source code. This module:
  - `initialize_prompts()`: pushes the baseline prompt templates used by the
    CrewAI agents into Phoenix (run once at startup / via a seed script).
  - `get_prompt(name)`: fetches the current version of a named prompt at
    runtime, so prompt edits in Phoenix take effect without a redeploy.

Falls back to local defaults if Phoenix is unreachable, so the app still
works even if PromptOps is down (logged as a warning).

Uses the `arize-phoenix-client` package's `phoenix.client.Client`, which
exposes prompts as versioned chat-message templates (not raw strings). We
store each prompt as a single-message template with `template_format="NONE"`
so Phoenix does no substitution itself -- our own code still does plain
Python `.format(...)` on the retrieved string, keeping call sites in
app/agents/crew.py unchanged.
"""
from phoenix.client import Client as PhoenixClient
from phoenix.client.types import PromptVersion

from app.core.config import settings
from app.core.logging import logger

_client = PhoenixClient(base_url=settings.PHOENIX_CLIENT_ENDPOINT)

# Baseline prompt templates for each CrewAI agent role. These are the source
# of truth ONLY at first-seed time; after that, Phoenix's stored version wins.
DEFAULT_PROMPTS: dict[str, str] = {
    "retriever_agent_backstory": (
        "You are a meticulous research assistant. Your job is to formulate "
        "the best possible search query for the user's question, retrieve "
        "relevant chunks from the knowledge base, and pass along only the "
        "chunks that are truly relevant, discarding noise."
    ),
    "synthesizer_agent_backstory": (
        "You are a precise technical writer. Using ONLY the provided context "
        "chunks, answer the user's question. Every factual claim must be "
        "traceable to a specific chunk. If the context does not contain the "
        "answer, say so explicitly rather than guessing."
    ),
    "verifier_agent_backstory": (
        "You are a strict fact-checker. Given a draft answer and the source "
        "chunks it was based on, verify every claim is actually supported by "
        "the chunks. Flag and remove unsupported claims. Attach citations "
        "(filename + page) to each remaining claim."
    ),
    "synthesizer_task_template": (
        "Conversation history:\n{history}\n\n"
        "User question: {question}\n\n"
        "Retrieved context:\n{context}\n\n"
        "Write a clear, well-cited answer using only the context above."
    ),
}


def initialize_prompts() -> None:
    """Seed Phoenix's Prompt Hub with the baseline templates, if not already present."""
    for name, template in DEFAULT_PROMPTS.items():
        try:
            version = PromptVersion(
                [{"role": "system", "content": template}],
                model_name=settings.OLLAMA_LLM_MODEL,
                model_provider="OLLAMA",
                template_format="NONE",  # we do our own str.format() at call sites
            )
            _client.prompts.create(name=name, version=version)
            logger.info("Seeded prompt '{}' into Phoenix", name)
        except Exception as e:
            # Likely already exists (Phoenix has no upsert here), or unreachable.
            logger.debug("Prompt '{}' not created (may already exist): {}", name, e)


def get_prompt(name: str) -> str:
    """Fetch the latest version of a prompt from Phoenix; fall back to local default."""
    try:
        version = _client.prompts.get(prompt_identifier=name)
        formatted = version.format()
        return formatted.messages[0]["content"]
    except Exception as e:
        logger.warning("Could not fetch prompt '{}' from Phoenix, using local default: {}", name, e)
        return DEFAULT_PROMPTS.get(name, "")