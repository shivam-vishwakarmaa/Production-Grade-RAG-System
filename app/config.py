from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    database_url: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/rag"
    llm_api_key: str = ""
    llm_base_url: str = "https://api.openai.com/v1"
    docs_source_url: str = "https://github.com/fastapi/fastapi.git"

    class Config:
        env_file = ".env"

settings = Settings()
