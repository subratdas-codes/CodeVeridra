from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    llm_provider: Literal["gemini", "groq"] = "gemini"

    gemini_api_key: SecretStr | None = None
    groq_api_key: SecretStr | None = None

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    top_k: int = Field(default=5, ge=1)

    max_recovery_attempts: int = Field(default=3, ge=0, le=10)

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"

    model_config = SettingsConfigDict(
        env_file=ROOT_DIR / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
