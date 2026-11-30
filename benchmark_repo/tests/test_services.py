"""Tests verifying services, models, utils, and client under SDK."""

from unittest.mock import MagicMock, patch
import pytest
import openai
from app.utils import get_sdk_version, format_prompt
from app.services import summarize_text, create_report


def test_format_prompt():
    """Verify prompt formatting utility."""
    assert format_prompt("  hello world  ") == "hello world"


def test_get_sdk_version():
    """Verify SDK version retrieval."""
    version = get_sdk_version()
    assert isinstance(version, str)
    assert len(version) > 0


def test_summarize_text_success():
    """Verify report creation and text summarization."""
    with patch("app.services.get_completion", return_value="Mocked summary"):
        report = create_report("Test content")
        assert report.raw_text == "Test content"
        assert report.summary == "Mocked summary"
        assert report.to_dict()["summary"] == "Mocked summary"


def test_client_get_completion_v0_vs_v1():
    """Verify SDK completion wrapper behavior."""
    from app.client import get_completion

    if openai.__version__.startswith("0."):
        mock_resp = {"choices": [{"message": {"content": "v0 response"}}]}
        with patch("openai.ChatCompletion.create", return_value=mock_resp):
            res = get_completion("Hello")
            assert res == "v0 response"
    else:
        # On v1+: requires migrated client instance
        import app.client
        assert hasattr(app.client, "client"), "client.py must instantiate an OpenAI client in v1+"
        mock_choice = MagicMock()
        mock_choice.message.content = "v1 response"
        mock_resp = MagicMock()
        mock_resp.choices = [mock_choice]
        with patch.object(app.client.client.chat.completions, "create", return_value=mock_resp):
            res = get_completion("Hello")
            assert res == "v1 response"


def test_services_exception_handling():
    """Verify exception handling during SDK failure."""
    if openai.__version__.startswith("0."):
        exc_cls = openai.error.OpenAIError
    else:
        exc_cls = openai.OpenAIError

    with patch("app.services.get_completion", side_effect=exc_cls("API rate limit")):
        with pytest.raises(RuntimeError, match="SDK failure"):
            summarize_text("Fail text")
