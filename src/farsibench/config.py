"""Application configuration via environment variables."""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # Transcription API keys
    elevenlabs_api_key: str = ""
    openai_api_key: str = ""

    # Translation API keys
    anthropic_api_key: str = ""
    google_api_key: str = ""

    # Model overrides
    anthropic_model: str = "claude-sonnet-4-6"
    openai_model: str = "gpt-4o"
    google_model: str = "gemini-2.5-pro"
    whisper_model_size: str = "base"

    # Runtime
    max_concurrent_requests: int = 5
    http_retry_attempts: int = 3
    cache_dir: str = str(Path.home() / ".cache" / "farsibench")

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}

    @property
    def elevenlabs_live(self) -> bool:
        return bool(self.elevenlabs_api_key)

    @property
    def openai_live(self) -> bool:
        return bool(self.openai_api_key)

    @property
    def anthropic_live(self) -> bool:
        return bool(self.anthropic_api_key)

    @property
    def google_live(self) -> bool:
        return bool(self.google_api_key)

    @property
    def cache_path(self) -> Path:
        p = Path(self.cache_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p


_settings: Settings | None = None


def get_settings() -> Settings:
    """Get the global Settings instance, creating it on first call.

    Tests can reset via `_reset_settings()` to pick up env changes.
    """
    global _settings  # noqa: PLW0603
    if _settings is None:
        _settings = Settings()
    return _settings


def _reset_settings() -> None:
    """Reset cached settings. For use in tests only."""
    global _settings  # noqa: PLW0603
    _settings = None
