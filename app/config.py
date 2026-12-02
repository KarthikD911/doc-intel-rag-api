from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM provider settings
    llm_api_key: str = ""
    llm_base_url: str | None = None
    llm_model: str = "gpt-4o-mini"
    llm_timeout_s: int = 30
    llm_max_retries: int = 2
    llm_json_mode: bool = True

    # Local embeddings and storage paths
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    chroma_dir: str = "data/chroma"
    sqlite_path: str = "data/meta.db"

    # Chunking, retrieval, and upload limits
    chunk_size: int = 800
    chunk_overlap: int = 150
    top_k: int = 5
    ask_top_k: int = 10
    hybrid_search: bool = True
    rrf_k: int = 60
    min_score: float = 0.52
    max_upload_mb: int = 10

    @field_validator("llm_base_url", mode="before")
    @classmethod
    def empty_base_url_to_none(cls, value: str | None) -> str | None:
        # Treating blank LLM_BASE_URL= in .env as None keeps the OpenAI SDK default URL intact
        if isinstance(value, str) and not value.strip():
            return None
        return value


settings = Settings()