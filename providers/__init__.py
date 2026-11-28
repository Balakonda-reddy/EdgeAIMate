"""Provider factory. Add new backends here; the UI does not change."""

import os

from .base import ModelProvider, ProviderError
from .ollama_provider import OllamaProvider

DEFAULT_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL = "qwen2.5:0.5b"
DEFAULT_TIMEOUT_SECONDS = 120.0


def _timeout_from_env() -> float:
    raw = os.getenv("REQUEST_TIMEOUT_SECONDS", str(DEFAULT_TIMEOUT_SECONDS))
    try:
        value = float(raw)
    except ValueError as exc:
        raise ProviderError(f"REQUEST_TIMEOUT_SECONDS must be a number, got '{raw}'.") from exc
    if value <= 0:
        raise ProviderError("REQUEST_TIMEOUT_SECONDS must be greater than 0.")
    return value


def get_provider(model: str | None = None) -> ModelProvider:
    """Build the provider selected by LLM_PROVIDER (default: ollama).

    `model` overrides OLLAMA_MODEL when given.
    """
    name = os.getenv("LLM_PROVIDER", "ollama").lower()
    if name == "ollama":
        return OllamaProvider(
            base_url=os.getenv("OLLAMA_BASE_URL", DEFAULT_BASE_URL),
            model=model or os.getenv("OLLAMA_MODEL", DEFAULT_MODEL),
            timeout=_timeout_from_env(),
        )
    raise ProviderError(f"Unknown LLM_PROVIDER '{name}'. Supported: ollama.")
