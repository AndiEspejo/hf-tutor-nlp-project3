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
    assert settings.openrouter_base_url == "https://openrouter.ai/api/v1"


def test_load_settings_fails_without_api_key(monkeypatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    with pytest.raises(ConfigError, match="OPENROUTER_API_KEY is not set"):
        load_settings(env_file=None)


def test_load_settings_allows_missing_key_when_not_required(monkeypatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    settings = load_settings(env_file=None, require_api_key=False)

    assert settings.openrouter_api_key == ""


def test_analytics_db_lives_next_to_the_checkpoints(tmp_path: Path) -> None:
    settings = Settings(openrouter_api_key="k", data_dir=tmp_path)

    assert settings.analytics_db == tmp_path / "analytics.sqlite"


def test_provider_defaults_to_openrouter(monkeypatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    for name in ("HF_TUTOR_PROVIDER", "HF_TUTOR_CHAT_MODEL", "HF_TUTOR_JUDGE_MODEL"):
        monkeypatch.delenv(name, raising=False)

    settings = load_settings(env_file=None)

    assert settings.provider == "openrouter"
    assert settings.chat_model == Settings.chat_model


def test_openrouter_defaults_are_explicit(monkeypatch) -> None:
    for name in ("HF_TUTOR_PROVIDER", "HF_TUTOR_CHAT_MODEL", "HF_TUTOR_JUDGE_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")

    settings = load_settings(env_file=None)

    assert (settings.provider, settings.chat_model, settings.judge_model) == (
        "openrouter",
        "qwen/qwen-2.5-72b-instruct",
        "meta-llama/llama-3.3-70b-instruct",
    )


def test_unsupported_provider_is_a_config_error(monkeypatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    monkeypatch.setenv("HF_TUTOR_PROVIDER", "gemini")

    with pytest.raises(
        ConfigError, match="HF_TUTOR_PROVIDER must be one of: openrouter, anthropic; got 'gemini'"
    ):
        load_settings(env_file=None)


def test_anthropic_provider_requires_its_own_key(monkeypatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    monkeypatch.setenv("HF_TUTOR_PROVIDER", "anthropic")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    with pytest.raises(ConfigError, match="ANTHROPIC_API_KEY is not set"):
        load_settings(env_file=None)


def test_anthropic_provider_uses_claude_defaults_and_skips_the_openrouter_key(monkeypatch) -> None:
    monkeypatch.setenv("HF_TUTOR_PROVIDER", " ANTHROPIC ")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("HF_TUTOR_CHAT_MODEL", raising=False)
    monkeypatch.delenv("HF_TUTOR_JUDGE_MODEL", raising=False)

    settings = load_settings(env_file=None)

    assert settings.provider == "anthropic"
    assert settings.anthropic_api_key == "sk-ant-test"
    assert settings.chat_model == "claude-sonnet-5-5"
    assert settings.judge_model == "claude-haiku-5-5"
    assert settings.openrouter_api_key == ""


def test_anthropic_provider_keeps_explicit_model_overrides(monkeypatch) -> None:
    monkeypatch.setenv("HF_TUTOR_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    monkeypatch.setenv("HF_TUTOR_CHAT_MODEL", "claude-opus-4-1")

    assert load_settings(env_file=None).chat_model == "claude-opus-4-1"


def test_anthropic_provider_allows_a_missing_key_when_not_required(monkeypatch) -> None:
    monkeypatch.setenv("HF_TUTOR_PROVIDER", "anthropic")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    settings = load_settings(env_file=None, require_api_key=False)

    assert settings.anthropic_api_key == ""


def test_drive_reporting_is_off_by_default(monkeypatch) -> None:
    for var in (
        "HF_TUTOR_DRIVE_REPORT",
        "HF_TUTOR_DRIVE_TOKEN",
        "HF_TUTOR_DRIVE_MCP_URL",
        "HF_TUTOR_DRIVE_PROJECT",
    ):
        monkeypatch.delenv(var, raising=False)

    settings = load_settings(env_file=None, require_api_key=False)

    assert settings.drive_report is False
    assert settings.drive_access_token == ""
    assert settings.drive_mcp_url == "https://drivemcp.googleapis.com/mcp/v1self"
    assert settings.drive_project == ""


def test_drive_reporting_reads_its_env_vars(monkeypatch) -> None:
    monkeypatch.setenv("HF_TUTOR_DRIVE_REPORT", "true")
    monkeypatch.setenv("HF_TUTOR_DRIVE_TOKEN", "t0k")
    monkeypatch.setenv("HF_TUTOR_DRIVE_MCP_URL", "https://drivemcp.googleapis.com/mcp/v1")
    monkeypatch.setenv("HF_TUTOR_DRIVE_PROJECT", "my-quota-project")

    settings = load_settings(env_file=None, require_api_key=False)

    assert (
        settings.drive_report,
        settings.drive_mcp_url,
        settings.drive_access_token,
        settings.drive_project,
    ) == (
        True,
        "https://drivemcp.googleapis.com/mcp/v1",
        "t0k",
        "my-quota-project",
    )


def test_drive_project_env_var(monkeypatch) -> None:
    monkeypatch.delenv("HF_TUTOR_DRIVE_PROJECT", raising=False)
    settings = load_settings(env_file=None, require_api_key=False)
    assert settings.drive_project == ""

    monkeypatch.setenv("HF_TUTOR_DRIVE_PROJECT", "my-quota-project")
    settings = load_settings(env_file=None, require_api_key=False)
    assert settings.drive_project == "my-quota-project"
