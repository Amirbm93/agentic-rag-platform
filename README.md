# Agentic RAG Platform

A fully open-source, self-hosted **Contextual Agentic RAG** document search
platform. OpenWebUI provides the chat interface; the backend ingests PDFs
with Docling, indexes them into PGVector via LlamaIndex, retrieves and
answers with a CrewAI multi-agent pipeline, and is fully traced/evaluated via
Arize Phoenix and RAGAs.

See [`doc/architecture.md`](doc/architecture.md) for the full design and
[`doc/api-contract.md`](doc/api-contract.md) for the REST API reference
(Swagger UI is also live at `/docs` once deployed).

## Stack

| Concern | Tool |
|---|---|
| Document preprocessing | [Docling](https://github.com/DS4SD/docling) |
| RAG framework / vector store client | [LlamaIndex](https://www.llamaindex.ai/) |
| Vector store | PostgreSQL + [pgvector](https://github.com/pgvector/pgvector) |
| Multi-agent orchestration | [CrewAI](https://www.crewai.com/) |
| LLM + embedding hosting | [Ollama](https://ollama.com/) |
| PromptOps / tracing / observability | [Arize Phoenix](https://phoenix.arize.com/) |
| RAG evaluation | [RAGAs](https://docs.ragas.io/) |
| Frontend | [OpenWebUI](https://github.com/open-webui/open-webui) |
| API framework | FastAPI (auto Swagger/OpenAPI) |

## Repository layout

```
backend/
  app/
    api/          REST endpoints (native + OpenAI-compatible for OpenWebUI)
    ingestion/    Docling preprocessing, contextual chunking, ingestion pipeline
    rag/          PGVector store, hybrid retrieval + re-ranking, conversation memory
    agents/       CrewAI crew (Retriever / Synthesizer / Verifier) + tools
    prompts/      Arize Phoenix prompt registry (externalized prompts)
    eval/         RAGAs evaluation harness
    core/         config, db, logging, tracing bootstrap
  scripts/        CLI utilities (bulk ingestion)
  tests/          API smoke tests
docker/
  docker-compose.yml   full stack: postgres, ollama, phoenix, backend, openwebui
  Dockerfile.backend
doc/
  architecture.md      design + data flow
  api-contract.md      REST API reference
  diagrams/            (add architecture/sequence diagrams here)
  deck/                (add presentation slides here)
```

## Quickstart

### 1. Clone and configure

```bash
git clone <this-repo-url> agentic-rag
cd agentic-rag
cp backend/.env.example backend/.env   # only needed for local (non-Docker) runs
```

### 2. Bring up the full stack

```bash
cd docker
docker compose up -d --build
```

This starts: `postgres` (pgvector), `ollama`, `phoenix`, `backend` (FastAPI),
`openwebui`.

### 3. Pull the Ollama models (first run only)

```bash
docker exec -it rag-ollama ollama pull llama3.1:8b
docker exec -it rag-ollama ollama pull nomic-embed-text
```

> No GPU? Remove the `deploy.resources.reservations.devices` block for the
> `ollama` service in `docker/docker-compose.yml` — it will run on CPU
> (slower, but functional for a modest document set).

### 4. Ingest the document corpus

Download the PDFs from the shared Google Drive folder into
`docker/data/raw` (or any local folder), then either:

**Option A — via API (recommended for a few files):**
```bash
curl -X POST http://localhost:8000/api/v1/documents/ingest \
  -F "files=@/path/to/doc1.pdf" -F "files=@/path/to/doc2.pdf"
```

**Option B — bulk CLI, from inside the backend container:**
```bash
docker cp ./my_pdfs rag-backend:/data/raw
docker exec -it rag-backend python -m scripts.ingest_corpus /data/raw
```

Check ingestion status:
```bash
curl http://localhost:8000/api/v1/documents
```

### 5. Use the chat UI

Open **http://localhost:3000** (OpenWebUI). On first load:
1. Create a local account (stored only in your own OpenWebUI instance).
2. Go to **Settings → Connections → OpenAI API**, set:
   - Base URL: `http://backend:8000/api/v1`
   - API key: any placeholder value (not checked)
3. Select the **agentic-rag** model in a new chat and start asking questions
   about your ingested documents.

### 6. Explore traces & manage prompts

Open **http://localhost:6006** (Arize Phoenix) to see full traces of every
retrieval + agent call, and to edit the externalized prompts used by the
Retriever/Synthesizer/Verifier agents (`app/prompts/registry.py` defines the
baseline versions seeded on first startup).

### 7. Run the evaluation

```bash
# From backend/, with a labeled eval set (see eval_dataset.example.json)
cp eval_dataset.example.json eval_dataset.json   # then fill in real Q/A pairs
docker exec -it rag-backend python -m app.eval.ragas_eval
```
Results (faithfulness, answer_relevancy, context_precision, context_recall)
are written to `eval_results.json`.

## API documentation

Once the backend is running: **http://localhost:8000/docs** (Swagger UI).
See also [`doc/api-contract.md`](doc/api-contract.md).

## Running tests

```bash
cd backend
pip install -r requirements.txt
pytest tests/ -v
```

## Design choices

See [`doc/architecture.md`](doc/architecture.md) for the rationale behind:
chunking strategy, contextual-retrieval implementation, embedding/LLM model
choice, hybrid retrieval + LLM re-ranking, the 3-agent CrewAI decomposition,
OpenWebUI↔backend integration (OpenAI-compatible API), and the Docker Compose
deployment topology.
