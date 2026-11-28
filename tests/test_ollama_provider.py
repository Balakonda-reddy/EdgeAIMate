"""Provider tests with mocked HTTP. No live Ollama needed."""

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from providers import get_provider  # noqa: E402
from providers.base import (  # noqa: E402
    InvalidResponseError,
    ModelNotFoundError,
    ProviderError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from providers.ollama_provider import OllamaProvider  # noqa: E402

MODEL = "test-model:1b"
REQUEST = "providers.ollama_provider.requests.request"
MSG = [{"role": "user", "content": "hi"}]


@pytest.fixture
def provider() -> OllamaProvider:
    return OllamaProvider("http://example.invalid:11434/", MODEL, timeout=5)


def fake_response(json_data=None, lines=None, status=200) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status
    resp.json.return_value = json_data
    resp.iter_lines.return_value = lines or []
    if status >= 400:
        resp.raise_for_status.side_effect = requests.HTTPError(response=resp)
    return resp


def stream_lines(*chunks: str) -> list[bytes]:
    lines = [json.dumps({"message": {"content": c}, "done": False}).encode() for c in chunks]
    lines.append(json.dumps({"message": {"content": ""}, "done": True}).encode())
    return lines


def test_list_models(provider):
    with patch(REQUEST, return_value=fake_response({"models": [{"name": MODEL}]})):
        assert provider.list_models() == [MODEL]


def test_health_ok(provider):
    with patch(REQUEST, return_value=fake_response({"models": [{"name": MODEL}]})):
        provider.health_check()


def test_health_model_missing(provider):
    with patch(REQUEST, return_value=fake_response({"models": [{"name": "other"}]})):
        with pytest.raises(ModelNotFoundError, match="ollama pull"):
            provider.health_check()


def test_health_unavailable_retries_then_raises(provider):
    with patch(REQUEST, side_effect=requests.ConnectionError()) as mock_req, patch(
        "providers.ollama_provider.time.sleep"
    ):
        with pytest.raises(ProviderUnavailableError):
            provider.health_check()
    assert mock_req.call_count == 3


def test_invalid_tags_response(provider):
    with patch(REQUEST, return_value=fake_response({"unexpected": 1})):
        with pytest.raises(InvalidResponseError):
            provider.list_models()


def test_chat_stream_joins_chunks(provider):
    with patch(REQUEST, return_value=fake_response(lines=stream_lines("Hel", "lo"))):
        assert provider.chat(MSG) == "Hello"


def test_chat_sends_timeout_and_model(provider):
    with patch(REQUEST, return_value=fake_response(lines=stream_lines("x"))) as mock_req:
        provider.chat(MSG)
    kwargs = mock_req.call_args.kwargs
    assert kwargs["timeout"] == (5.0, 5)
    assert kwargs["json"]["model"] == MODEL
    assert mock_req.call_args.args[1] == "http://example.invalid:11434/api/chat"


def test_chat_timeout(provider):
    with patch(REQUEST, side_effect=requests.Timeout()):
        with pytest.raises(ProviderTimeoutError):
            provider.chat(MSG)


def test_chat_unavailable(provider):
    with patch(REQUEST, side_effect=requests.ConnectionError()):
        with pytest.raises(ProviderUnavailableError):
            provider.chat(MSG)


def test_chat_404_is_model_not_found(provider):
    with patch(REQUEST, return_value=fake_response(status=404)):
        with pytest.raises(ModelNotFoundError):
            provider.chat(MSG)


def test_chat_http_500_is_invalid_response(provider):
    with patch(REQUEST, return_value=fake_response(status=500)):
        with pytest.raises(InvalidResponseError, match="500"):
            provider.chat(MSG)


def test_chat_bad_json_line(provider):
    with patch(REQUEST, return_value=fake_response(lines=[b"not json"])):
        with pytest.raises(InvalidResponseError):
            provider.chat(MSG)


def test_chat_missing_content(provider):
    with patch(REQUEST, return_value=fake_response(lines=[b'{"done": false}'])):
        with pytest.raises(InvalidResponseError):
            provider.chat(MSG)


def test_chat_truncated_stream(provider):
    lines = stream_lines("partial")[:-1]  # no done marker
    with patch(REQUEST, return_value=fake_response(lines=lines)):
        with pytest.raises(InvalidResponseError):
            provider.chat(MSG)


def test_config_defaults(monkeypatch):
    for var in ("LLM_PROVIDER", "OLLAMA_BASE_URL", "OLLAMA_MODEL", "REQUEST_TIMEOUT_SECONDS"):
        monkeypatch.delenv(var, raising=False)
    p = get_provider()
    assert p.name == "Ollama"
    assert p.model == "qwen2.5:0.5b"


def test_config_from_env(monkeypatch):
    monkeypatch.setenv("OLLAMA_MODEL", "custom:1b")
    assert get_provider().model == "custom:1b"


def test_config_bad_timeout(monkeypatch):
    monkeypatch.setenv("REQUEST_TIMEOUT_SECONDS", "abc")
    with pytest.raises(ProviderError):
        get_provider()


def test_config_unknown_provider(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "nope")
    with pytest.raises(ProviderError):
        get_provider()
