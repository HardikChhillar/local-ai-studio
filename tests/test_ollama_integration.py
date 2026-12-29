"""Needs a running Ollama and the configured model. Skipped otherwise (a skip is NOT a pass)."""
import pytest

from app.config import get_settings
from app.models.chat_deepseek import DeepSeekChatProvider

p = DeepSeekChatProvider(get_settings())


def _ready():
    try:
        return get_settings().chat_model in p.installed_models()
    except Exception:
        return False


pytestmark = [pytest.mark.ollama, pytest.mark.skipif(not _ready(), reason="Ollama or the chat model is not available")]


def test_real_chat_roundtrip():
    out = p.chat([{"role": "user", "content": "Reply with the single word: pong"}])
    assert isinstance(out, str) and out


def test_tool_calling_probe_reports_truthfully():
    res = p.probe_tool_calling()
    assert "tool_calling_works" in res  # True or False are both acceptable; we only require honesty
