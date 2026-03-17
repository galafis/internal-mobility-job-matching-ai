"""Tests for the settings module."""

from __future__ import annotations

from pathlib import Path

from src.config.settings import (
    APISettings,
    AppSettings,
    DataSettings,
    MatchingSettings,
    get_settings,
)


class TestSettings:
    """Tests for configuration settings."""

    def test_get_settings_returns_app_settings(self) -> None:
        settings = get_settings()
        assert isinstance(settings, AppSettings)

    def test_data_defaults(self) -> None:
        data = DataSettings()
        assert data.seed == 42
        assert data.num_employees == 500
        assert data.num_jobs == 80
        assert data.num_courses == 120

    def test_matching_defaults(self) -> None:
        matching = MatchingSettings()
        assert matching.text_weight == 0.55
        assert matching.structured_weight == 0.45
        assert matching.top_k == 10
        assert matching.embedding_model == "all-MiniLM-L6-v2"

    def test_api_defaults(self) -> None:
        api = APISettings()
        assert api.host == "0.0.0.0"  # noqa: S104
        assert api.port == 8000
        assert api.debug is False

    def test_project_root_is_directory(self) -> None:
        settings = get_settings()
        assert isinstance(settings.project_root, Path)
        assert settings.project_root.exists()

    def test_settings_singleton(self) -> None:
        s1 = get_settings()
        s2 = get_settings()
        assert s1 is s2
