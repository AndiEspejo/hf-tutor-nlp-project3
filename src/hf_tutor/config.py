"""Runtime configuration loaded from environment variables and an optional .env file."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from hf_tutor.agents.i18n import DEFAULT_LANGUAGE, SUPPORTED_LANGUAGES


class ConfigError(RuntimeError):
    """Raised when required configuration is missing or invalid."""


@dataclass(frozen=True)
class Settings:
    openrouter_api_key: str
    chat_model: str = "qwen/qwen-2.5-72b-instruct"
    judge_model: str = "meta-llama/llama-3.3-70b-instruct"
    embedding_model: str = "intfloat/multilingual-e5-small"
    data_dir: Path = Path("data")
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    language: str = DEFAULT_LANGUAGE

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def checkpoint_db(self) -> Path:
        return self.data_dir / "checkpoints.sqlite"

    @property
    def analytics_db(self) -> Path:
        return self.data_dir / "analytics.sqlite"


def load_settings(env_file: str | Path | None = ".env", *, require_api_key: bool = True) -> Settings:
    """Build Settings from the environment, reading `env_file` first when given."""
    if env_file is not None:
        load_dotenv(env_file, override=False)

    api_key = os.getenv("OPENROUTER_API_KEY", "")
    if require_api_key and not api_key:
        raise ConfigError(
            "OPENROUTER_API_KEY is not set; add it to a .env file in the project root (see README)"
        )

    language = os.getenv("HF_TUTOR_LANGUAGE", DEFAULT_LANGUAGE).strip().lower()
    if language not in SUPPORTED_LANGUAGES:
        raise ConfigError(
            f"HF_TUTOR_LANGUAGE must be one of: {', '.join(SUPPORTED_LANGUAGES)}; got {language!r}"
        )

    return Settings(
        openrouter_api_key=api_key,
        chat_model=os.getenv("HF_TUTOR_CHAT_MODEL", Settings.chat_model),
        judge_model=os.getenv("HF_TUTOR_JUDGE_MODEL", Settings.judge_model),
        embedding_model=os.getenv("HF_TUTOR_EMBEDDING_MODEL", Settings.embedding_model),
        data_dir=Path(os.getenv("HF_TUTOR_DATA_DIR", str(Settings.data_dir))),
        language=language,
    )
