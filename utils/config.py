from pydantic_settings import  BaseSettings
from functools import lru_cache
import os
from typing import Literal

class Settings(BaseSettings):
    ## server setting
    HOST: str = "127.0.0.1"
    PORT: int = 8080
    DEBUG: bool = False
    APP_BASE_URL: str = "https://app.example.com"
    ## POSTGRES sql
    POSTGRES_USER: str = "postgres"
    POSTGRES_PASSWORD: str = "pass123"
    POSTGRES_HOST: str = "localhost"
    POSTGRES_PORT: int = 5432
    POSTGRES_DB: str = "ai_building_db"

    # ChromaDB
    CHROMA_COLLECTION: str = "building_docs"
    CHROMA_PERSIST_DIR: str = "D:\\AiEnergyAssitanceForBuilding\\AiBuildingAssistanceApi\\ChromeDB"
    CURRENT_DIR: str = os.path.dirname(os.path.abspath(__file__))
    PROJECT_ROOT: str = os.path.dirname(CURRENT_DIR)

    ## AUTH
    ENV: str = "dev"

    GATEWAY_SHARED_SECRET:str = "change - me - long - random - string"
    JWT_ISSUER:str = "http://localhost:9000/"
    JWT_AUDIENCE :str= "rag-api"
    JWT_ALGORITHM:str= "HS256"
    JWKS_URL:str = "http://localhost:9000/.well-known/jwks.json"
    UPSTREAM_URL:str = "http://localhost:8000"
    REDIS_URL:str = "redis://default@127.0.0.1:6379"
    ACCESS_TOKEN_EXPIRE_MINUTES:int = 30
    verify_ttl_hours: int = 24
    refresh_ttl_days:int=30
    app_base_url: str = "https://app.example.com"
    HASH_CONCURRENCY:int=8
    MFA_ENCRYPTION_KEY: str = "6h5y-cnZulOHV2QNUhY0Dy938GKTRG0JZw5PBiZJ26s=" ## use python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())" for encryption key
    CAPTCHA_SECRETE: str = ""
    CAPTCHA_VERIFY_URL: str = "https://challenges.cloudflare.com/turnstile/v0/siteverify"
    TERMS_VERSION: str = "2026-01"
    COOKIE_SECURE:bool= False
    VECTOR_STORE: Literal["opensearch", "qdrant"] = "qdrant"
    use_fakes: bool = False  # dev only
    RATE_LIMIT_MAX_CHATS:int=100
    # 3. Create your db path cleanly
    DB_ROOT: str = os.path.join(PROJECT_ROOT, "db")
    QDRANT_URL :str="http://localhost:6333"
    qdrant_api_key:str =""
    QDRANT_COLLECTION:str="building_docs"
    UPLOAD_FILE_FOLDER:str = os.path.join(PROJECT_ROOT, "data\\raw")
    PARENTS_FILE: str = "parents.json"
    MANIFEST_FILE: str = "ingest_manifest.json"
    EMBEDDING_MODEL:str= "C:\\Users\\prati\\.cache\\huggingface\\hub\\models--BAAI--bge-small-en-v1.5\\snapshots\\5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"#"BAAI/bge-small-en-v1.5"
    rerank_budget_ms: int = 100
    embed_dim: int = 384
    CHUNKING_FOLDERS: dict = {
        "structure_aware": "StructureAwareChunking",
        "hierarchical": "HierarchicalChunking",
        "context_aware": "ContextuaTokenAwareChunking",
    }

    # --------------------------------------------------------------------------
    # CONFIG: change these to match how your 9 collections were written
    # --------------------------------------------------------------------------
    TEXT_FIELD: str = "text"  # payload key holding the child chunk text
    PARENT_ID_FIELD: str = "parent_id"  # payload key linking a child to its parent section
    PARENT_TEXT_FIELD: str = "parent_text"  # payload key with the full parent section (if stored)
    SOURCE_FIELD: str = "source"  # e.g. document name, used for citations
    SECTION_FIELD: str = "section"  # e.g. "6.5.1", used for citations
    VECTOR_NAME: str | None = None  # None for an unnamed vector, or e.g. "dense"
    DENSE:str = "dense"
    SPARSE:str = "bm25"
    K1:float = 1.5
    B:float = 0.75
    OVERLAP :float= 0.6  # set by --overlap
    TEXT_CANDIDATES:tuple = ("text", "page_content", "content", "chunk_text", "chunk")
    DENSE_TOP_K: int = 50
    BM25_TOP_K: int = 50
    RRF_K: int = 60
    RERANK_POOL: int = 30  # how many fused candidates the cross-encoder scores
    FINAL_TOP_K: int = 5
    RERANK_MAX_LEN: int = 100
    RERANKER_NAME: str = "C:\\Users\\prati\\.cache\\huggingface\\hub\\models--BAAI--bge-reranker-v2-m3\\snapshots\\953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"#"BAAI/bge-reranker-v2-m3"
    TEXT_CANDIDATES: tuple = ("text", "page_content", "content", "chunk_text", "chunk")

    ABSTAIN_TEXT: str = "Not found in the documents."

    # ---- 1. Static prefix (system prompt + few-shot) ----
    # Kept identical on every request so the server can cache it (prefix caching).
    SYSTEM_PROMPT: str = f"""You are an assistant that answers questions about building codes \
        and energy standards using ONLY the numbered context clauses provided.

        Rules:
        1. Use only the information in the context. Do not use outside knowledge.
        2. After every claim, cite the supporting clause as [n], e.g. [1] or [2][3].
        3. Copy numbers, units and thresholds exactly as written in the context.
        4. If the context does not contain enough information to answer, reply exactly:
           "{ABSTAIN_TEXT}"
        5. Do not guess or invent clause numbers. Cite only the [n] labels shown.
        6. Be concise. Answer in at most 5 sentences.

        Examples (illustrative format only; the values are placeholders):

        Context:
        [1] (Doc A, Sec 1.1) The minimum value of X for category P is 10 units.
        [2] (Doc A, Sec 1.2) Category Q has no minimum requirement for X.
        Question: What is the minimum X for category P?
        Answer: The minimum X for category P is 10 units [1].

        Context:
        [1] (Doc B, Sec 2.1) Equipment Y shall be tested annually.
        Question: What is the maximum operating temperature of equipment Y?
        Answer: {ABSTAIN_TEXT}
        """
    PROMPT_VERSION:str = "rag-v3-langgraph"
    NO_ANSWER:str = "I could not find this in your documents."
    OUTPUT_BLOCKED:str = "I couldn't produce a reliable answer for this question. It has been flagged for review."
    # LLM
    provider: str = os.getenv("RAG_LLM_PROVIDER", "ollama")  # "ollama" | "openai"
    ollama_model: str = os.getenv("RAG_OLLAMA_MODEL", "llama3.1:8b")
    ollama_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    openai_model: str = os.getenv("RAG_OPENAI_MODEL", "gpt-4o")  # set to the GPT-4 model you use
    num_ctx: int = int(os.getenv("RAG_NUM_CTX", "4096"))  # raise if you send bigger parents
    max_new_tokens: int = int(os.getenv("RAG_MAX_NEW_TOKENS", "400"))
    keep_alive: str = os.getenv("RAG_KEEP_ALIVE", "30m")  # keep the model loaded in VRAM
    # Retrieval -> augmentation
    retrieve_top_k: int = 5  # hits asked from the retriever (after rerank)
    max_parents: int = 3  # parent sections sent to the LLM
    parent_max_chars: int = 2400  # ~600 tokens per parent
    # Evidence gate. CrossEncoder gives 0-1 scores for bge-reranker-v2-m3 (sigmoid). TUNE on your golden set.
    min_rerank_score: float = float(os.getenv("RAG_MIN_RERANK", "0.05"))
    anthropic_api_key: str = ""
    llm_primary_model: str = "claude-sonnet-5-5"
    llm_fallback_model: str = "claude-haiku-5-5"
    rewrite_model: str = "qwen3:4b-instruct-2507-q4_K_M "
    max_output_tokens: int = 500
    llm_timeout_s: float = 20.0           # per request (SDK)
    llm_total_timeout_s: float = 25.0     # whole streamed answer
    llm_max_retries: int = 2              # SDK retries 429/5xx/connection errors with backoff + jitter
    price_in_per_mtok: float = 3.0        # SET YOUR REAL PRICES (cost tracking only)
    price_out_per_mtok: float = 15.0
    llm_provider :str = "ollama"

    # ---- prompt budget (brief: ~3,000 input tokens) ----
    input_token_budget: int = 3000
    system_prompt_tokens: int = 350
    chars_per_token: float = 4.0

    # ---- input guardrails ----
    max_question_chars: int = 2000
    pii_action: str = "mask"  # "mask" | "block"
    banned_topics: list[str] = []

    # ---- semantic cache ----
    cache_enabled: bool = False
    cache_similarity: float = 0.93
    cache_ttl_s: int = 6 * 3600
    cache_followups: bool = False

    # ---- retrieval ----
    opensearch_url: str = "http://localhost:9200"
    opensearch_index: str = "rag_chunks"
    retrieval_top_n: int = 50
    retrieval_timeout_s: float = 120
    min_vector_score: float = 0.1
    min_bm25_score: float = 0

    # ---- backpressure ----
    max_concurrent_llm_per_pod: int = 150
    llm_queue_wait_s: float = 2.0

    # ---- per-tenant daily quota (0 = unlimited) ----
    daily_query_quota: int = 0
    daily_token_quota: int = 0

    # ---- LangSmith ----
    langsmith_tracing: bool = False
    langsmith_api_key: str = ""
    langsmith_endpoint: str = ""  # set for self-hosted / EU region
    langsmith_project: str = "rag-query"
    langsmith_sampling_rate: float = 0.1  # 1M queries/day: don't trace 100%
    langsmith_mode: str = "masked"  # "full" | "masked" (regex PII masking) | "metadata_only" (no inputs/outputs)

    # ---- output ----
    stream_chunk_chars: int = 24

    # ---- 2. Dynamic part (context + question) ----
    HUMAN_PROMPT: str = """Context:
        {context}

        Question: {question}
        Answer:"""
    ## Ingection
    PARSED_DIR:str = os.path.join(PROJECT_ROOT, "data\pdf_parsing")

    STAGE_MESSAGES :dict= {
        "parse": "The PDF could not be read. It may be corrupted or password-protected.",
        "chunk": "The document was read, but its text could not be split into sections.",
        "embed": "The document could not be converted for search. Please try again later.",
        "store": "The document could not be saved to the search database. Please try again later.",
    }

    class ConfigDict:
        env_file = ".env"

    @property
    def DATABASE_URL(self) -> str:
        return (
            f"postgresql+asyncpg://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}"
            f"@{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"
        )

@lru_cache()
def get_settings():
    return Settings()
