from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="MEDRAG_")

    qdrant_url: str = "http://localhost:6333"
    live_alias: str = "med_kb_live"
    dense_dim: int = 768

    query_encoder: str = "ncbi/MedCPT-Query-Encoder"
    article_encoder: str = "ncbi/MedCPT-Article-Encoder"
    reranker: str = "ncbi/MedCPT-Cross-Encoder"
    sparse_model: str = "Qdrant/bm25"

settings = Settings()
