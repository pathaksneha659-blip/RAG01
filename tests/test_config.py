"""Offline tests for provider settings."""

import pytest

from app.config import Settings


def test_settings_load_groq_key_and_model_from_environment(monkeypatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    monkeypatch.setenv("GROQ_MODEL", "test-groq-model")

    settings = Settings(_env_file=None)

    assert settings.require_groq_api_key() == "test-groq-key"
    assert settings.groq_model == "test-groq-model"


def test_missing_groq_key_reports_groq_configuration(monkeypatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    settings = Settings(_env_file=None, groq_api_key=None)

    with pytest.raises(RuntimeError, match="GROQ_API_KEY is missing"):
        settings.require_groq_api_key()
