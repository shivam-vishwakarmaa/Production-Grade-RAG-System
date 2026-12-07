from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    database_url: str = "postgresql://postgres:postgres@localhost:5432/rag"
    llm_api_key: str = ""
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"
    docs_source_url: str = "https://github.com/fastapi/fastapi.git"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    chunk_size_tokens: int = 500
    chunk_overlap_tokens: int = 50
    semantic_similarity_threshold: float = 0.72
    otel_exporter: str = "console"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()

