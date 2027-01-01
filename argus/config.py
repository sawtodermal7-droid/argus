"""Application configuration loaded from environment variables using pydantic-settings."""

from functools import lru_cache
from pathlib import Path
from typing import Optional
from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Central configuration for Argus services.

    Never commit secrets directly. Values are loaded from environment variables
    or a local .env file.
    """

    model_config = SettingsConfigDict(
        env_file=(str(REPO_ROOT / ".env"), ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    env: str = Field(
        default="development",
        description="Deployment environment (development, test, production)",
    )
    database_url: str = Field(
        default="postgresql+asyncpg://argus:argus@localhost:5432/argus",
        description="Async database connection string",
    )
    redis_url: str = Field(
        default="redis://localhost:6379",
        description="Redis connection URL for arq job queue",
    )
    github_webhook_secret: str = Field(
        default="",
        validation_alias=AliasChoices(
            "GITHUB_WEBHOOK_SECRET", "WEBHOOK_SECRET", "github_webhook_secret"
        ),
        description="Secret key used to verify GitHub webhook HMAC signatures",
    )
    github_app_id: Optional[str] = Field(
        default=None,
        description="GitHub App ID for installation authentication",
    )
    github_private_key_path: Optional[str] = Field(
        default=None,
        description="File path to the GitHub App private key PEM",
    )
    groq_api_key: Optional[str] = Field(
        default=None,
        description="Groq API key for LLM inference",
    )
    groq_model: str = Field(
        default="openai/gpt-oss-120b",
        validation_alias=AliasChoices("GROQ_MODEL", "groq_model"),
        description="Groq-hosted LLM model ID",
    )
    groq_requests_per_minute: int = Field(
        default=20,
        validation_alias=AliasChoices(
            "GROQ_REQUESTS_PER_MINUTE", "groq_requests_per_minute"
        ),
        description="Maximum Groq API requests allowed per minute",
    )
    groq_tokens_per_minute: int = Field(
        default=6000,
        validation_alias=AliasChoices(
            "GROQ_TOKENS_PER_MINUTE", "groq_tokens_per_minute"
        ),
        description="Maximum estimated Groq tokens allowed per minute",
    )
    max_diff_tokens_per_call: int = Field(
        default=3000,
        description="Maximum estimated diff tokens per LLM review request",
    )
    max_comments_per_review: int = Field(
        default=15,
        description="Maximum inline comments posted to GitHub per review",
    )
    api_key: str = Field(
        default="",
        description="API key required for protected endpoints (X-API-Key)",
    )
    max_webhook_body_bytes: int = Field(
        default=25 * 1024 * 1024,
        ge=1,
        description="Maximum webhook request body size in bytes (default 25 MiB, matching GitHub's 25 MB webhook limit)",
    )
    max_patch_size: int = Field(
        default=20000,
        description="Maximum character length of a diff patch before skipping file",
    )
    max_index_files: int = Field(
        default=500,
        description="Maximum number of files indexed per repository commit",
    )
    enable_definition_lookup: bool = Field(
        default=False,
        description="Enable definition lookup for called names in diff lines during retrieval",
    )
    enable_test_doc_demotion: bool = Field(
        default=False,
        description="Rank test and documentation chunks lower than source chunks during retrieval",
    )
    enable_diff_line_exclusion: bool = Field(
        default=False,
        description="Exclude only chunks overlapping changed diff lines instead of the whole file",
    )
    job_timeout: int = Field(
        default=900,
        description="Maximum execution timeout in seconds for background jobs (default 15 minutes)",
    )
    log_level: str = Field(
        default="INFO",
        description="Standard logging level (DEBUG, INFO, WARNING, ERROR)",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings singleton."""
    return Settings()
