"""
Centralized application configuration.
All values are overridable via environment variables / .env file.
"""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- App ---
    APP_NAME: str = "agentic-rag-backend"
    API_V1_PREFIX: str = "/api/v1"
    ENVIRONMENT: str = "development"

    # --- Postgres / PGVector ---
    POSTGRES_HOST: str = "postgres"
    POSTGRES_PORT: int = 5432
    POSTGRES_DB: str = "ragdb"
    POSTGRES_USER: str = "raguser"
    POSTGRES_PASSWORD: str = "ragpass"
    PGVECTOR_TABLE: str = "document_chunks"
    PGVECTOR_EMBED_DIM: int = 768  # nomic-embed-text dimension

    @property
    def postgres_dsn(self) -> str:
        return (
            f"postgresql://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}"
            f"@{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"
        )

    # --- Ollama ---
    OLLAMA_BASE_URL: str = "http://ollama:11434"
    OLLAMA_LLM_MODEL: str = "llama3.1:8b"
    OLLAMA_EMBED_MODEL: str = "nomic-embed-text"
    OLLAMA_CONTEXT_MODEL: str = "llama3.1:8b"  # used for contextual-retrieval annotation
    OLLAMA_REQUEST_TIMEOUT: float = 120.0

    # --- Chunking ---
    CHUNK_SIZE: int = 512
    CHUNK_OVERLAP: int = 64

    # --- Docling ---
    # OCR (EasyOCR, torch-based) is only needed for scanned/image PDFs. Most
    # invoices/reports are "born-digital" (already have an embedded text
    # layer), so OCR is skipped by default to save significant memory/CPU --
    # important on memory-constrained machines. Set to true if you need to
    # ingest scanned documents.
    DOCLING_ENABLE_OCR: bool = False

    # --- Contextual Retrieval ---
    # When true (default), an extra LLM call is made per chunk to generate a
    # short situating context sentence before embedding (Anthropic-style
    # contextual retrieval). This roughly doubles ingestion's CPU/LLM load.
    # Set to false to skip it entirely and embed raw chunks directly --
    # useful on constrained hardware (e.g. no GPU, limited RAM/CPU) to get
    # ingestion working first; re-enable once resources allow.
    ENABLE_CONTEXTUAL_CHUNKING: bool = True

    # --- Chat pipeline mode ---
    # When true, /chat and the OpenAI-compatible endpoint use a fast
    # single-retrieval + single-LLM-call path (app/agents/fast_rag.py)
    # instead of the full CrewAI 3-agent pipeline (Retriever -> Synthesizer
    # -> Verifier). The full CrewAI pipeline is the intended production
    # architecture, but its multi-step agent reasoning can take many minutes
    # per question on CPU-only/constrained hardware. Use fast mode for quick
    # local testing; set to false to exercise the full agentic pipeline.
    USE_FAST_RAG_MODE: bool = False

    # --- Retrieval ---
    # NOTE: LLMRerank makes one extra LLM call PER candidate chunk to score
    # relevance -- with RETRIEVAL_TOP_K=12 that's 12 additional sequential
    # LLM calls per question, which is very slow on CPU-only/constrained
    # hardware (can add many minutes on top of the 3 CrewAI agent steps).
    # Defaulting reranking off and using a smaller top_k keeps retrieval to
    # simple vector-similarity scoring (no extra LLM calls). Re-enable
    # USE_RERANKER once you have more compute headroom (GPU or more CPU
    # cores), since it does improve retrieval quality.
    RETRIEVAL_TOP_K: int = 6
    RERANK_TOP_N: int = 4
    USE_RERANKER: bool = False

    # --- Arize Phoenix ---
    PHOENIX_COLLECTOR_ENDPOINT: str = "http://phoenix:6006"
    PHOENIX_PROJECT_NAME: str = "agentic-rag"
    PHOENIX_CLIENT_ENDPOINT: str = "http://phoenix:6006"  # for prompt hub / REST client

    # --- Conversation memory ---
    MAX_MEMORY_TURNS: int = 10

    # --- Documents source ---
    RAW_DOCS_DIR: str = "/data/raw"
    PROCESSED_DOCS_DIR: str = "/data/processed"


settings = Settings()