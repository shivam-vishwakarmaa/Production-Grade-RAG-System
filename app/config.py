import os

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
_DEFAULT_OPENAI_MODEL = "gpt-4o-mini"

_PROVIDER_PREFIX_DEFAULTS = (
    ("gsk_", "https://api.groq.com/openai/v1", "openai/gpt-oss-20b"),
    ("xai-", "https://api.x.ai/v1", "grok-3-mini"),
    ("AIza", "https://generativelanguage.googleapis.com/v1beta/openai/", "gemini-2.5-flash"),
)


class Settings(BaseSettings):
    database_url: str = "postgresql://postgres:postgres@localhost:5432/rag"
    llm_api_key: str = ""
    llm_base_url: str = _DEFAULT_OPENAI_BASE_URL
    llm_model: str = _DEFAULT_OPENAI_MODEL
    docs_source_url: str = "https://github.com/fastapi/fastapi.git"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    chunk_size_tokens: int = 500
    chunk_overlap_tokens: int = 50
    semantic_similarity_threshold: float = 0.72
    otel_exporter: str = "console"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    @model_validator(mode="after")
    def _resolve_provider_defaults(self) -> "Settings":
        """Auto-select compatible base URL & model from key prefix when left unset/default."""
        if not self.llm_base_url.strip():
            self.llm_base_url = _DEFAULT_OPENAI_BASE_URL
        if not self.llm_model.strip():
            self.llm_model = _DEFAULT_OPENAI_MODEL

        effective_key = (self.llm_api_key or os.environ.get("OPENAI_API_KEY", "")).strip()
        for prefix, default_base_url, default_model in _PROVIDER_PREFIX_DEFAULTS:
            if effective_key.startswith(prefix):
                if self.llm_base_url == _DEFAULT_OPENAI_BASE_URL:
                    self.llm_base_url = default_base_url
                if self.llm_model == _DEFAULT_OPENAI_MODEL:
                    self.llm_model = default_model
                break
        return self


settings = Settings()

