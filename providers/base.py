"""Model provider interface. The UI depends only on this module."""

from abc import ABC, abstractmethod
from typing import Iterator

Message = dict[str, str]  # {"role": "user" | "assistant" | "system", "content": "..."}


class ProviderError(Exception):
    """Base error. The message is safe to show to the user."""


class ProviderUnavailableError(ProviderError):
    """Backend cannot be reached."""


class ModelNotFoundError(ProviderError):
    """Backend is up but the configured model is not available."""


class ProviderTimeoutError(ProviderError):
    """Backend did not answer in time."""


class InvalidResponseError(ProviderError):
    """Backend returned something unexpected."""


class ModelProvider(ABC):
    """Contract every backend (Ollama, KServe, vLLM) must implement."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Backend display name."""

    @property
    @abstractmethod
    def model(self) -> str:
        """Configured model name."""

    @abstractmethod
    def list_models(self) -> list[str]:
        """Return the model names the backend can serve."""

    @abstractmethod
    def health_check(self) -> None:
        """Return None if backend and model are ready, else raise ProviderError."""

    @abstractmethod
    def chat_stream(self, messages: list[Message]) -> Iterator[str]:
        """Yield response text chunks for the given conversation."""

    def chat(self, messages: list[Message]) -> str:
        """Return the full response (default: join the stream)."""
        return "".join(self.chat_stream(messages))
