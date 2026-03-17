"""Centralised application settings using Pydantic v2 BaseSettings."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class DataSettings(BaseSettings):
    """Data generation configuration."""

    model_config = SettingsConfigDict(env_prefix="DATA_")

    seed: int = Field(default=42, alias="DATA_SEED")
    num_employees: int = Field(default=500, alias="DATA_NUM_EMPLOYEES")
    num_jobs: int = Field(default=80, alias="DATA_NUM_JOBS")
    num_courses: int = Field(default=120, alias="DATA_NUM_COURSES")


class MatchingSettings(BaseSettings):
    """Matching engine configuration."""

    model_config = SettingsConfigDict(env_prefix="MATCHING_")

    embedding_model: str = Field(
        default="all-MiniLM-L6-v2",
        alias="MATCHING_EMBEDDING_MODEL",
    )
    text_weight: float = Field(default=0.55, alias="MATCHING_TEXT_WEIGHT")
    structured_weight: float = Field(
        default=0.45, alias="MATCHING_STRUCTURED_WEIGHT",
    )
    top_k: int = Field(default=10, alias="MATCHING_TOP_K")


class APISettings(BaseSettings):
    """API server configuration."""

    model_config = SettingsConfigDict(env_prefix="API_")

    host: str = Field(default="0.0.0.0", alias="API_HOST")  # noqa: S104
    port: int = Field(default=8000, alias="API_PORT")
    debug: bool = Field(default=False, alias="API_DEBUG")


class AppSettings(BaseSettings):
    """Root settings aggregating all sub-configurations."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    data: DataSettings = Field(default_factory=DataSettings)
    matching: MatchingSettings = Field(default_factory=MatchingSettings)
    api: APISettings = Field(default_factory=APISettings)

    project_root: Path = PROJECT_ROOT


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    """Return cached application settings singleton."""
    return AppSettings()
