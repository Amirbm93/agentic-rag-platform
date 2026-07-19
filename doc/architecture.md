# Architecture

## Overview

```
                 ┌──────────────┐
                 │  OpenWebUI   │  (chat UI, port 3000)
                 └──────┬───────┘
                         │ OpenAI-compatible REST
                         ▼
                 ┌──────────────────────┐
                 │   FastAPI Backend    │  (port 8000)
                 │  /api/v1/*           │
                 └──────┬───────────────┘
                         │
        ┌────────────────┼────────────────────┐
        ▼                ▼                     ▼
 ┌─────────────┐  ┌───────────────┐   ┌──────────────────┐
 │  Ingestion  │  │  CrewAI Crew   │   │  Conversation /   │
 │  Pipeline   │  │ (Retriever ->  │   │  Prompt / Eval     │
 │  (Docling)  │  │  Synthesizer ->│   │  stores            │
 │             │  │  Verifier)     │   │                     │
 └──────┬──────┘  └──────┬─────────┘   └─────────┬───────────┘
        │                │                        │
        ▼                ▼                        ▼
 ┌─────────────────────────────────────────────────────────┐
 │      Postgres + pgvector  (vector index + app tables)   │
 └─────────────────────────────────────────────────────────┘
        ▲                ▲
        │                │
 ┌──────┴──────┐  ┌───────┴───────┐        ┌───────────────┐
 │   Ollama    │  │   Ollama      │        │ Arize Phoenix │
 │ (embeddings)│  │   (LLM)       │◄──────►│ tracing + hub │
 └─────────────┘  └───────────────┘        └───────────────┘
```

## Ingestion workflow

1. **Docling** parses each PDF into a structured document (headings, tables,
   reading order preserved), exported to Markdown.
2. **Chunking**: `MarkdownNodeParser` splits along headings first, then a
   `SentenceSplitter` enforces a max chunk size (512 tokens, 64 overlap).
3. **Contextual Retrieval (Anthropic-style)**: for every chunk, a fast LLM
   call (Ollama) generates 1-2 sentences describing how the chunk situates
   within the full document. This context is **prepended to the chunk before
   embedding** — the embedded vector represents the contextualized text,
   while the original raw chunk is kept in metadata for display/citation.
   This significantly improves retrieval recall for chunks that are
   ambiguous in isolation (e.g. "the fee is 3%" with no antecedent).
4. **Embedding**: Ollama `nomic-embed-text` embeds each contextualized chunk.
5. **Indexing**: vectors + metadata (`doc_id`, `filename`, `page_label`,
   `raw_text`) are upserted into a `pgvector`-backed Postgres table via
   LlamaIndex's `PGVectorStore`, which also builds a text-search index to
   support hybrid (dense + sparse) retrieval.
6. Each document's ingestion status is tracked in a `document_registry` table.

## Retrieval + Agentic pipeline

The **Contextual Agentic RAG** flow runs a 3-agent CrewAI crew per user turn:

| Agent | Responsibility |
|---|---|
| **Retriever** | Reformulates the user question into a search query, calls the `search_knowledge_base` tool (hybrid PGVector retrieval, top-12), discards irrelevant chunks. |
| **Synthesizer** | Drafts an answer using *only* the retrieved chunks, informed by recent conversation history. |
| **Verifier** | Cross-checks every claim in the draft against the source chunks, strips unsupported claims, attaches final `[filename, page]` citations. |

Retrieval itself is hybrid (dense vector + sparse/BM25-style text search via
Postgres full-text search) followed by an **LLM-based re-ranker** that scores
each of the top-12 candidates for relevance to the query and keeps the top-4.

## Conversation memory

Turns are persisted per `session_id` in `conversations` /
`conversation_messages` tables. The last N turns (default 10) are formatted
and injected into the Synthesizer agent's task prompt so follow-up questions
resolve pronouns/context correctly.

## PromptOps & Observability (Arize Phoenix)

- **Tracing**: `openinference-instrumentation-llama-index` and
  `-crewai` auto-instrument every LLM call, embedding call, and retrieval
  step, exporting OTLP spans to Phoenix. Every user turn is fully traceable
  end-to-end in the Phoenix UI (port 6006).
- **Prompt externalization**: agent backstories and task templates are
  registered in Phoenix's Prompt Hub at startup (`initialize_prompts()`) and
  fetched at runtime (`get_prompt(name)`), so prompt iteration doesn't
  require a code deploy.

## Evaluation (RAGAs)

`app/eval/ragas_eval.py` runs a labeled Q/A set through the live pipeline and
scores:
- **faithfulness** — is the answer grounded in retrieved context?
- **answer_relevancy** — does it address the question asked?
- **context_precision** — how much of the retrieved context was relevant?
- **context_recall** — did retrieval surface the necessary information?

Results are written to `eval_results.json` and can be inspected alongside
traces in Phoenix.

## Frontend integration

OpenWebUI is added as a custom **OpenAI API connection** pointing at
`http://backend:8000/api/v1`. The backend implements the minimal subset of
the OpenAI Chat Completions API (`/models`, `/chat/completions`) needed for
OpenWebUI to treat it as a model provider — no OpenWebUI plugin/function
code required.

## Deployment

Everything ships as a single `docker-compose.yml` (see `/docker`):
`postgres` (pgvector image) · `ollama` · `phoenix` · `backend` · `openwebui`.
