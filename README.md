# Agentic RAG Platform

A fully open-source, self-hosted **Contextual Agentic RAG** document search
platform. OpenWebUI provides the chat interface; the backend ingests PDFs
with Docling, indexes them into PGVector via LlamaIndex, retrieves and
answers with a CrewAI multi-agent pipeline, and is fully traced/evaluated via
Arize Phoenix and RAGAs.

See [`doc/architecture.md`](doc/architecture.md) for the full design,
[`doc/api-contract.md`](doc/api-contract.md) for the REST API reference
(Swagger UI is also live at `/docs` once deployed), and
[`doc/deployment_report.pdf`](doc/deployment_report.pdf) for a full account
of what changed during real-world deployment and why (dependency fixes, bug
fixes, and the hardware-driven configuration below).

> **Deployment note:** this repo was deployed and verified end-to-end on a
> modest machine (8GB RAM, no dedicated GPU). A few defaults below reflect
> that reality -- every underlying capability is still fully implemented and
> can be switched back on given more capable hardware. See
> [`doc/deployment_report.pdf`](doc/deployment_report.pdf) for the complete
> list of what was found, fixed, and why each configuration choice was made.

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

## Current deployment configuration vs. baseline design

The full baseline design (contextual chunking, LLM re-ranking, the complete
3-agent CrewAI pipeline, an 8B model) is entirely implemented in this
codebase. On the reference deployment machine (8GB RAM, CPU only), a few
settings are tuned down by default so the system is practically testable;
all are simple config flags to reverse.

| Setting | Baseline | Currently deployed as | Where |
|---|---|---|---|
| Contextual chunking (per-chunk LLM context) | on | **off** | `ENABLE_CONTEXTUAL_CHUNKING=false` |
| LLM-based re-ranking | on | **off** | `USE_RERANKER=false` |
| Retrieval candidates (top-k) | 12 | **6** | `RETRIEVAL_TOP_K=6` |
| Docling OCR | on | **off** (born-digital PDFs don't need it) | `DOCLING_ENABLE_OCR=false` |
| LLM model | llama3.1:8b | **llama3.2:1b** | `OLLAMA_LLM_MODEL` |
| Chat pipeline | CrewAI 3-agent (Retriever→Synthesizer→Verifier) | **Fast mode**: one retrieval + one direct LLM call | `USE_FAST_RAG_MODE=true`, see `app/agents/fast_rag.py` |

The full CrewAI multi-agent pipeline (`app/agents/crew.py`) is unchanged and
remains the intended production path -- it has been confirmed to start
correctly and retrieve real, correct content via real tool calls, but was not
observed to complete within a practical time window on CPU-only hardware
with only 2 allocated cores. Set `USE_FAST_RAG_MODE=false` to use it (expect
several minutes per question on constrained hardware; expect much faster
results with a GPU or more CPU headroom).

## Repository layout

```
backend/
  app/
    api/          REST endpoints (native + OpenAI-compatible for OpenWebUI)
    ingestion/    Docling preprocessing, contextual chunking, ingestion pipeline
    rag/          PGVector store, hybrid retrieval + re-ranking, conversation memory
    agents/       CrewAI crew (Retriever / Synthesizer / Verifier) + tools,
                  plus fast_rag.py (single-call fallback for constrained hardware)
    prompts/      Arize Phoenix prompt registry (externalized prompts)
    eval/         RAGAs evaluation harness
    core/         config, db, logging, tracing bootstrap
  scripts/        CLI utilities (bulk ingestion)
  tests/          API smoke tests
docker/
  docker-compose.yml   full stack: postgres, ollama, phoenix, backend, openwebui
  Dockerfile.backend
doc/
  architecture.md          design + data flow
  api-contract.md          REST API reference
  deployment_report.pdf    full deployment log: bugs found/fixed, config changes, verified status
  assignment_status.docx   requirement-by-requirement status against the assignment brief
  diagrams/                architecture diagram
  deck/                    assignment presentation + deployment summary deck
```

## Quickstart

### 1. Clone and configure

```bash
git clone https://github.com/Amirbm93/agentic-rag-platform.git
cd agentic-rag-platform
cp backend/.env.example backend/.env   # only needed for local (non-Docker) runs
```

### 2. Bring up the full stack

```bash
cd docker
docker compose up -d --build
```

This starts: `postgres` (pgvector), `ollama`, `phoenix`, `backend` (FastAPI),
`openwebui`.

> **No GPU / limited RAM?** The `ollama` service in `docker/docker-compose.yml`
> has no GPU reservation by default (it was removed for this exact reason --
> a GPU reservation block will fail to start entirely on a machine without an
> NVIDIA GPU + toolkit). If you do have a GPU, see
> [`doc/deployment_report.pdf`](doc/deployment_report.pdf) for how to add it
> back.

### 3. Pull the Ollama models (first run only)

```bash
docker exec -it rag-ollama ollama pull llama3.2:1b
docker exec -it rag-ollama ollama pull nomic-embed-text
```

> Swap `llama3.2:1b` for a larger model (e.g. `llama3.1:8b`) if your hardware
> can comfortably run it -- update `OLLAMA_LLM_MODEL` (and
> `OLLAMA_CONTEXT_MODEL` if re-enabling contextual chunking) in
> `docker/docker-compose.yml` to match.

### 4. Ingest the document corpus

Download the PDFs from the shared Google Drive folder into a local folder,
then either:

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

Or trigger ingestion of everything already mounted at `/data/raw` via the API
(runs as a background task, returns immediately):
```bash
curl -X POST http://localhost:8000/api/v1/documents/ingest-directory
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

With `USE_FAST_RAG_MODE=true` (the current default), expect an answer in
roughly 30-60 seconds on modest hardware. With it set to `false` (the full
CrewAI pipeline), expect several minutes on CPU-only/constrained hardware.

### 6. Explore traces & manage prompts

Open **http://localhost:6006** (Arize Phoenix) to see full traces of every
retrieval + agent call, and to edit the externalized prompts used by the
Retriever/Synthesizer/Verifier agents (`app/prompts/registry.py` defines the
baseline versions seeded on first startup, with a local fallback if Phoenix
is unreachable).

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

See [`doc/deployment_report.pdf`](doc/deployment_report.pdf) for the full,
honest account of what was found and fixed while actually deploying this
system: dependency version conflicts, genuine code defects (and their
fixes), infrastructure issues encountered (and resolved), and the currently
verified working status of each component.

