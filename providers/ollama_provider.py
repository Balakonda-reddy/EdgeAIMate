"""Ollama HTTP API provider."""

import json
import logging
import time
from typing import Iterator

import requests

from .base import (
    InvalidResponseError,
    Message,
    ModelNotFoundError,
    ModelProvider,
    ProviderTimeoutError,
    ProviderUnavailableError,
)

logger = logging.getLogger(__name__)

CONNECT_TIMEOUT_SECONDS = 5.0
HEALTH_RETRIES = 2  # health check is idempotent, so a small retry is safe


class OllamaProvider(ModelProvider):
    def __init__(self, base_url: str, model: str, timeout: float) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._timeout = (CONNECT_TIMEOUT_SECONDS, timeout)  # (connect, read)

    @property
    def name(self) -> str:
        return "Ollama"

    @property
    def model(self) -> str:
        return self._model

    def _request(self, method: str, path: str, **kwargs) -> requests.Response:
        try:
            response = requests.request(
                method, f"{self._base_url}{path}", timeout=self._timeout, **kwargs
            )
            response.raise_for_status()
            return response
        except requests.ConnectionError as exc:
            raise ProviderUnavailableError(
                "Cannot reach Ollama. Check that it is running "
                "(`systemctl status ollama`) and that OLLAMA_BASE_URL is correct."
            ) from exc
        except requests.Timeout as exc:
            raise ProviderTimeoutError(
                "Ollama did not respond in time. CPU inference can be slow; "
                "increase REQUEST_TIMEOUT_SECONDS or use a smaller model."
            ) from exc
        except requests.HTTPError as exc:
            status = exc.response.status_code
            if status == 404:
                raise ModelNotFoundError(self._not_found_message()) from exc
            raise InvalidResponseError(f"Ollama returned HTTP {status}.") from exc

    def _not_found_message(self) -> str:
        return f"Model '{self._model}' is not installed. Run: ollama pull {self._model}"

    def list_models(self) -> list[str]:
        response = self._request("GET", "/api/tags")
        try:
            return [m["name"] for m in response.json()["models"]]
        except (ValueError, KeyError, TypeError) as exc:
            raise InvalidResponseError("Unexpected reply from Ollama /api/tags.") from exc

    def health_check(self) -> None:
        models: list[str] = []
        for attempt in range(HEALTH_RETRIES + 1):
            try:
                models = self.list_models()
                break
            except (ProviderUnavailableError, ProviderTimeoutError):
                if attempt == HEALTH_RETRIES:
                    raise
                time.sleep(0.5)
        if self._model not in models:
            raise ModelNotFoundError(self._not_found_message())

    def chat_stream(self, messages: list[Message]) -> Iterator[str]:
        start = time.monotonic()
        payload = {"model": self._model, "messages": messages, "stream": True}
        response = self._request("POST", "/api/chat", json=payload, stream=True)
        got_done = False
        try:
            for line in response.iter_lines():
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except ValueError as exc:
                    raise InvalidResponseError("Ollama sent an invalid response.") from exc
                if "error" in data:
                    raise InvalidResponseError(f"Ollama error: {data['error']}")
                try:
                    chunk = data["message"]["content"]
                except (KeyError, TypeError) as exc:
                    raise InvalidResponseError("Ollama response is missing content.") from exc
                if chunk:
                    yield chunk
                if data.get("done"):
                    got_done = True
                    break
        except requests.Timeout as exc:
            raise ProviderTimeoutError(
                "Ollama stopped responding mid-reply. Increase REQUEST_TIMEOUT_SECONDS."
            ) from exc
        except requests.ConnectionError as exc:
            raise ProviderUnavailableError("Connection to Ollama was lost.") from exc
        finally:
            response.close()
        if not got_done:
            raise InvalidResponseError("Ollama reply ended unexpectedly.")
        logger.info("chat finished model=%s duration=%.1fs", self._model, time.monotonic() - start)
