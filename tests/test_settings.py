import os

import pytest
from pydantic import ValidationError

from src.config.settings import Settings, get_settings


@pytest.fixture(autouse=True)
def isolate_settings(monkeypatch):
    # Settings reads environment names case-insensitively.
    for name in tuple(os.environ):
        if name.lower() in Settings.model_fields:
            monkeypatch.delenv(name)
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    get_settings.cache_clear()
    try:
        yield
    finally:
        get_settings.cache_clear()


def test_defaults():
    settings = Settings()
    assert settings.llm_provider == "gemini"
    assert settings.embedding_model == "sentence-transformers/all-MiniLM-L6-v2"
    assert settings.top_k == 5
    assert settings.max_recovery_attempts == 3
    assert settings.log_level == "INFO"


@pytest.mark.parametrize("provider", ["gemini", "groq"])
def test_supported_provider(provider):
    assert Settings(llm_provider=provider).llm_provider == provider


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("llm_provider", "unsupported"),
        ("top_k", 0),
        ("top_k", -1),
        ("max_recovery_attempts", -1),
        ("max_recovery_attempts", 11),
        ("log_level", "VERBOSE"),
    ],
)
def test_invalid_setting(field, value):
    with pytest.raises(ValidationError) as exc:
        Settings(**{field: value})
    assert [error["loc"] for error in exc.value.errors()] == [(field,)]


@pytest.mark.parametrize("attempts", [0, 10])
def test_recovery_boundaries(attempts):
    assert Settings(max_recovery_attempts=attempts).max_recovery_attempts == attempts


@pytest.mark.parametrize("level", ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"])
def test_log_level(level):
    assert Settings(log_level=level).log_level == level


def test_api_keys_are_masked():
    settings = Settings(
        gemini_api_key="test-only-gemini", groq_api_key="test-only-groq"
    )
    for key, expected in (
        (settings.gemini_api_key, "test-only-gemini"),
        (settings.groq_api_key, "test-only-groq"),
    ):
        assert key.get_secret_value() == expected
        assert str(key) == "**********"
        assert expected not in repr(settings)
        assert expected not in settings.model_dump_json()


def test_environment_loading(monkeypatch, tmp_path):
    env_file = tmp_path / "test.env"
    env_file.write_text(
        "LLM_PROVIDER=gemini\nMAX_RECOVERY_ATTEMPTS=7\n", encoding="utf-8"
    )
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("TOP_K", "8")
    settings = Settings(_env_file=env_file)
    assert settings.llm_provider == "groq"
    assert settings.top_k == 8
    assert settings.max_recovery_attempts == 7


def test_settings_cache(monkeypatch):
    monkeypatch.setenv("TOP_K", "2")
    first = get_settings()
    monkeypatch.setenv("TOP_K", "9")
    assert get_settings() is first
    assert first.top_k == 2

    get_settings.cache_clear()
    refreshed = get_settings()
    assert refreshed is not first
    assert refreshed.top_k == 9
