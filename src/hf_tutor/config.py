"""Configuración en runtime cargada de variables de entorno y un archivo .env opcional."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


class ConfigError(RuntimeError):
    """Se lanza cuando falta configuración requerida o es inválida."""


DEFAULT_PROVIDER = "openrouter"
SUPPORTED_PROVIDERS = ("openrouter", "anthropic")
API_KEY_ENV = {"openrouter": "OPENROUTER_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}
DEFAULT_CHAT_MODELS = {
    "openrouter": "qwen/qwen-2.5-72b-instruct",
    "anthropic": "claude-sonnet-5-5",
}
DEFAULT_JUDGE_MODELS = {
    "openrouter": "meta-llama/llama-3.3-70b-instruct",
    "anthropic": "claude-haiku-5-5",
}


DEFAULT_DRIVE_MCP_URL = "https://drivemcp.googleapis.com/mcp/v1self"
_TRUTHY = {"1", "true", "yes", "y"}


@dataclass(frozen=True)
class Settings:
    openrouter_api_key: str
    chat_model: str = DEFAULT_CHAT_MODELS["openrouter"]
    judge_model: str = DEFAULT_JUDGE_MODELS["openrouter"]
    embedding_model: str = "intfloat/multilingual-e5-small"
    data_dir: Path = Path("data")
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    provider: str = DEFAULT_PROVIDER
    anthropic_api_key: str = ""
    drive_report: bool = False
    drive_mcp_url: str = DEFAULT_DRIVE_MCP_URL
    drive_access_token: str = ""
    drive_project: str = ""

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
    """Construye Settings desde el entorno, leyendo primero `env_file` cuando se da."""
    if env_file is not None:
        load_dotenv(env_file, override=False)

    provider = os.getenv("HF_TUTOR_PROVIDER", DEFAULT_PROVIDER).strip().lower()
    if provider not in SUPPORTED_PROVIDERS:
        raise ConfigError(
            f"HF_TUTOR_PROVIDER must be one of: {', '.join(SUPPORTED_PROVIDERS)}; got {provider!r}"
        )

    key_var = API_KEY_ENV[provider]
    api_key = os.getenv(key_var, "")
    if require_api_key and not api_key:
        raise ConfigError(f"{key_var} is not set; add it to a .env file in the project root (see README)")

    return Settings(
        openrouter_api_key=os.getenv("OPENROUTER_API_KEY", ""),
        chat_model=os.getenv("HF_TUTOR_CHAT_MODEL") or DEFAULT_CHAT_MODELS[provider],
        judge_model=os.getenv("HF_TUTOR_JUDGE_MODEL") or DEFAULT_JUDGE_MODELS[provider],
        embedding_model=os.getenv("HF_TUTOR_EMBEDDING_MODEL", Settings.embedding_model),
        data_dir=Path(os.getenv("HF_TUTOR_DATA_DIR", str(Settings.data_dir))),
        provider=provider,
        anthropic_api_key=os.getenv("ANTHROPIC_API_KEY", ""),
        drive_report=os.getenv("HF_TUTOR_DRIVE_REPORT", "").strip().lower() in _TRUTHY,
        drive_mcp_url=os.getenv("HF_TUTOR_DRIVE_MCP_URL", DEFAULT_DRIVE_MCP_URL).strip(),
        drive_access_token=os.getenv("HF_TUTOR_DRIVE_TOKEN", "").strip(),
        drive_project=os.getenv("HF_TUTOR_DRIVE_PROJECT", "").strip(),
    )
