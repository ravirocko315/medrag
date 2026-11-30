from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="MEDRAG_", extra="ignore")

    qdrant_url: str = "http://localhost:6333"
    live_alias: str = "med_kb_live"
    dense_dim: int = 768

    query_encoder: str = "ncbi/MedCPT-Query-Encoder"
    article_encoder: str = "ncbi/MedCPT-Article-Encoder"
    reranker: str = "ncbi/MedCPT-Cross-Encoder"
    sparse_model: str = "Qdrant/bm25"

    # Service. The API trusts tenant/policy headers ONLY from a caller that
    # presents this shared secret. Unset = refuse to serve, unless dev mode is on.
    internal_token: str | None = None
    allow_insecure_dev: bool = False

    # Fail fast instead of silently running the models on CPU.
    require_cuda: bool = False

    # LLM settings (Ollama by default; override via MEDRAG_* env vars).
    ollama_url: str = "http://localhost:11434"
    generator_model: str = "qwen2.5:7b"
    judge_model: str = "llama3.1:8b"
    llm_num_ctx: int = 8192
    llm_timeout: float = 180.0


settings = Settings()
