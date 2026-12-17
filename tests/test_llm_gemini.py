"""Native Gemini adapter tests."""

import pytest
from langchain_core.messages import AIMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from llm import config
from llm.client import create_chat_client, message_text


API_KEY = "fake-gemini-offline-test-key"
MODEL = "gemini-3.5-flash-lite"


@pytest.fixture
def native_settings(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "_ENV_FILE", tmp_path / ".env")
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("LLM_MODEL", MODEL)
    monkeypatch.setenv("LLM_API_KEY", API_KEY)
    monkeypatch.setenv("LLM_BASE_URL", "")
    monkeypatch.delenv("GOOGLE_GENAI_USE_VERTEXAI", raising=False)


def test_factory_creates_native_gemini_client(native_settings):
    chat = create_chat_client(json_mode=True, temperature=0.4)

    assert isinstance(chat, ChatGoogleGenerativeAI)
    assert chat.model.removeprefix("models/") == MODEL
    assert not chat.client.vertexai
    assert chat.base_url == "https://generativelanguage.googleapis.com"
    assert chat.temperature == 0.4
    assert chat.timeout == 30
    assert chat.response_mime_type == "application/json"
    assert chat.response_schema == {"type": "object", "additionalProperties": True}
    assert API_KEY not in repr(chat)


def test_extract_text_preserves_structured_message():
    message = AIMessage(content=[
        {"type": "reasoning", "reasoning": "hidden"},
        {"type": "text", "text": "Hello", "extras": {"signature": "test"}},
        {"type": "text", "text": " there"},
    ])
    original = message.model_dump()

    assert message_text(message) == "Hello there"
    assert message.model_dump() == original
