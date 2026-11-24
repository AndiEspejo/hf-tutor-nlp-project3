from pathlib import Path

import pytest

from hf_tutor.config import ConfigError, Settings, load_settings


def test_load_settings_reads_values_from_environment(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    monkeypatch.setenv("HF_TUTOR_CHAT_MODEL", "qwen/qwen-2.5-72b-instruct")
    monkeypatch.setenv("HF_TUTOR_DATA_DIR", str(tmp_path))

    settings = load_settings(env_file=None)

    assert settings.openrouter_api_key == "sk-test"
    assert settings.chat_model == "qwen/qwen-2.5-72b-instruct"
    assert settings.data_dir == tmp_path
    assert settings.chroma_dir == tmp_path / "chroma"
    assert settings.checkpoint_db == tmp_path / "checkpoints.sqlite"


def test_load_settings_applies_defaults(monkeypatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    for name in (
        "HF_TUTOR_CHAT_MODEL",
        "HF_TUTOR_JUDGE_MODEL",
        "HF_TUTOR_EMBEDDING_MODEL",
        "HF_TUTOR_DATA_DIR",
        "HF_TUTOR_LANGUAGE",
    ):
        monkeypatch.delenv(name, raising=False)

    settings = load_settings(env_file=None)

    assert settings == Settings(
        openrouter_api_key="sk-test",
        chat_model=Settings.chat_model,
        judge_model=Settings.judge_model,
        embedding_model=Settings.embedding_model,
        data_dir=Path("data"),
    )
    assert settings.language == "es"
    assert settings.openrouter_base_url == "https://openrouter.ai/api/v1"


def test_load_settings_fails_without_api_key(monkeypatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    with pytest.raises(ConfigError, match="OPENROUTER_API_KEY is not set"):
        load_settings(env_file=None)


def test_load_settings_allows_missing_key_when_not_required(monkeypatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    settings = load_settings(env_file=None, require_api_key=False)

    assert settings.openrouter_api_key == ""


def test_language_can_be_overridden_with_the_environment(monkeypatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    monkeypatch.setenv("HF_TUTOR_LANGUAGE", " EN ")

    assert load_settings(env_file=None).language == "en"


def test_unsupported_language_is_a_config_error(monkeypatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    monkeypatch.setenv("HF_TUTOR_LANGUAGE", "fr")

    with pytest.raises(ConfigError, match="HF_TUTOR_LANGUAGE must be one of: es, en; got 'fr'"):
        load_settings(env_file=None)


def test_analytics_db_lives_next_to_the_checkpoints(tmp_path: Path) -> None:
    settings = Settings(openrouter_api_key="k", data_dir=tmp_path)

    assert settings.analytics_db == tmp_path / "analytics.sqlite"
