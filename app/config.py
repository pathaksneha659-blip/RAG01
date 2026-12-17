"""Application settings loaded from environment variables or a local .env file."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Settings shared by the API, UI, and evaluation tools."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    openai_api_key: SecretStr | None = None
    openai_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"
    chroma_dir: Path = Path("chroma_db")
    chroma_collection: str = "document_pages"
    default_chunk_size: int = Field(default=800, ge=100, le=4000)
    default_chunk_overlap: int = Field(default=120, ge=0, le=3999)
    default_top_k: int = Field(default=4, ge=1, le=10)
    relevance_threshold: float = Field(default=0.25, ge=0.0, le=1.0)
    max_upload_mb: int = Field(default=25, ge=1, le=100)

    def api_key(self) -> str:
        """Return the configured API key or a useful setup error."""
        if self.openai_api_key is None or not self.openai_api_key.get_secret_value():
            raise RuntimeError(
                "OPENAI_API_KEY is missing. Copy .env.example to .env and add your key."
            )
        return self.openai_api_key.get_secret_value()


@lru_cache
def get_settings() -> Settings:
    """Load settings once so all application modules use the same configuration."""
    return Settings()
