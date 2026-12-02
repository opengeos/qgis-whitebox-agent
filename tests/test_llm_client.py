"""Tests for the Claude request and error handling in ``LLMClient``."""

import io
import json
import urllib.error
from unittest.mock import patch

import pytest

from whitebox_agent.core.llm_client import (
    LLMClient,
    LLMConfig,
    LLMProvider,
    claude_accepts_temperature,
)


class _FakeResponse(io.BytesIO):
    """A ``urlopen`` response that works as a context manager."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _claude_client(model=None):
    """Build a Claude client with a dummy API key.

    Args:
        model: Optional model id; the client default is used when omitted.

    Returns:
        An ``LLMClient`` for the Claude provider.
    """
    return LLMClient(LLMConfig(provider=LLMProvider.CLAUDE, api_key="k", model=model))


def _ok_body(content):
    """Encode a Messages API response with the given content blocks.

    Args:
        content: List of content block dicts.

    Returns:
        A fake ``urlopen`` response.
    """
    body = {"content": content, "stop_reason": "end_turn"}
    return _FakeResponse(json.dumps(body).encode())


@pytest.mark.parametrize(
    ("model", "accepts"),
    [
        ("claude-sonnet-5-5", False),
        ("claude-opus-5-5", False),
        ("claude-opus-4-7", False),
        ("claude-fable-5-2", False),
        ("claude-sonnet-4-6", True),
        ("claude-opus-4-6", True),
        ("claude-haiku-4-5", True),
        ("claude-sonnet-4-20250514", True),
        ("anthropic.claude-sonnet-4-5-20250929-v1:0", True),
        ("llama3.1", True),
    ],
)
def test_claude_accepts_temperature(model, accepts):
    """Verify which Claude models may be sent a temperature."""
    assert claude_accepts_temperature(model) is accepts


def test_default_and_retired_models_use_current_claude():
    """Verify retired Claude models resolve to the current default."""
    assert _claude_client().model == "claude-sonnet-5-5"
    assert _claude_client("claude-sonnet-4-5-20250929").model == "claude-sonnet-5-5"
    assert _claude_client("claude-opus-4-6").model == "claude-opus-4-6"


def test_claude_request_skips_temperature_and_reads_text_after_thinking():
    """Verify newer models get no temperature and thinking blocks are skipped."""
    content = [
        {"type": "thinking", "thinking": ""},
        {"type": "text", "text": '{"action": "explain", "text": "ok"}'},
    ]
    with patch("urllib.request.urlopen", return_value=_ok_body(content)) as urlopen:
        assert _claude_client().test_connection() is True

    payload = json.loads(urlopen.call_args.args[0].data)
    assert payload["model"] == "claude-sonnet-5-5"
    assert "temperature" not in payload


def test_claude_request_keeps_temperature_for_older_models():
    """Verify models that accept temperature still receive it."""
    content = [{"type": "text", "text": '{"action": "explain", "text": "ok"}'}]
    with patch("urllib.request.urlopen", return_value=_ok_body(content)) as urlopen:
        _claude_client("claude-sonnet-4-6").test_connection()

    payload = json.loads(urlopen.call_args.args[0].data)
    assert payload["temperature"] == 0.0


def test_test_connection_reports_http_error_details():
    """Verify a failed test keeps the HTTP status and the API's message."""
    body = json.dumps(
        {"type": "error", "error": {"type": "not_found_error", "message": "model: x"}}
    ).encode()
    error = urllib.error.HTTPError(
        "https://api.anthropic.com/v1/messages",
        404,
        "Not Found",
        {},
        io.BytesIO(body),
    )
    client = _claude_client()
    with patch("urllib.request.urlopen", side_effect=error):
        assert client.test_connection() is False

    assert "HTTP 404" in client.last_error
    assert "model: x" in client.last_error


def test_test_connection_redacts_api_key():
    """Verify the API key never appears in the stored error."""
    client = _claude_client()
    with patch(
        "urllib.request.urlopen",
        side_effect=urllib.error.URLError("bad url https://x.test/?key=k-secret"),
    ):
        client.config.api_key = "k-secret"
        assert client.test_connection() is False

    assert "k-secret" not in client.last_error
    assert "***" in client.last_error


def test_test_connection_rejects_non_dict_response():
    """Verify a JSON response that isn't an object fails cleanly."""
    client = _claude_client()
    with patch(
        "urllib.request.urlopen",
        return_value=_ok_body([{"type": "text", "text": "null"}]),
    ), patch.object(LLMClient, "_parse_response", return_value=None):
        assert client.test_connection() is False

    assert client.last_error.startswith("Unexpected response")
