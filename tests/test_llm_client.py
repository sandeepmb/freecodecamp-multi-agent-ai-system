"""Offline coverage for hosted LLM configuration and chat requests."""

import json
import os
from functools import partial

import httpx
import pytest
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from openai import AuthenticationError

from llm import client, config


API_KEY = "fake-offline-test-key"
BASE_URL = "https://api.groq.com/openai/v1"
MODEL = "openai/gpt-oss-20b"


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch, tmp_path):
    for name in ("LLM_PROVIDER", "LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL"):
        monkeypatch.delenv(name, raising=False)
    env_file = tmp_path / "project" / ".env"
    env_file.parent.mkdir()
    monkeypatch.setattr(config, "_ENV_FILE", env_file)
    return env_file


@pytest.fixture
def hosted_settings(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", API_KEY)
    monkeypatch.setenv("LLM_BASE_URL", BASE_URL)
    monkeypatch.setenv("LLM_MODEL", MODEL)


@pytest.fixture
def mock_endpoint(monkeypatch):
    def install(handler):
        transport = httpx.MockTransport(handler)
        monkeypatch.setattr(
            client, "_ChatHTTPClient", partial(client._ChatHTTPClient, transport=transport)
        )
        monkeypatch.setattr(
            client, "_AsyncChatHTTPClient", partial(client._AsyncChatHTTPClient, transport=transport)
        )

    return install


def completion(message):
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-offline",
            "object": "chat.completion",
            "created": 1,
            "model": MODEL,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", **message},
                "finish_reason": "tool_calls" if "tool_calls" in message else "stop",
            }],
        },
    )


def test_configuration_merges_dotenv_and_environment(isolated_settings, monkeypatch, tmp_path):
    isolated_settings.write_text(
        f"LLM_API_KEY={API_KEY}\nLLM_BASE_URL={BASE_URL}\nLLM_MODEL=file-model\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LLM_MODEL", MODEL)

    settings = config.load_llm_config()

    assert settings.api_key.get_secret_value() == API_KEY
    assert settings.base_url == BASE_URL
    assert settings.model == MODEL
    assert settings.provider == "openai_compatible"
    assert API_KEY not in repr(settings)
    assert API_KEY not in str(settings.api_key)
    assert "LLM_API_KEY" not in os.environ


def test_missing_key_reports_setting_without_legacy_fallback(monkeypatch, isolated_settings):
    isolated_settings.write_text(
        f"LLM_API_KEY={API_KEY}\nLLM_BASE_URL={BASE_URL}\nLLM_MODEL={MODEL}\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("LLM_API_KEY", "   ")
    monkeypatch.setenv("OPENAI_API_KEY", "legacy-key")

    with pytest.raises(ValueError, match="LLM_API_KEY") as exc:
        client.create_chat_client()
    assert API_KEY not in str(exc.value)
    assert "legacy-key" not in str(exc.value)


@pytest.mark.parametrize(("name", "value"), [
    ("LLM_API_KEY", "secret key"),
    ("LLM_BASE_URL", "https://username:secret@gateway.example/v1"),
    ("LLM_BASE_URL", "https://gateway.example/v1?key=secret"),
    ("LLM_BASE_URL", "https://gateway.example:secret/v1"),
    ("LLM_BASE_URL", "http://gateway.example/v1"),
    ("LLM_MODEL", "secret model"),
])
def test_invalid_configuration_omits_supplied_values(hosted_settings, monkeypatch, name, value):
    monkeypatch.setenv(name, value)

    with pytest.raises(ValueError, match=name) as exc:
        config.load_llm_config()
    assert value not in str(exc.value)
    assert "secret" not in str(exc.value)


def test_client_uses_custom_endpoint_and_temperature(hosted_settings, monkeypatch, mock_endpoint):
    monkeypatch.setenv("LLM_BASE_URL", "https://gateway.example/custom/v1")
    seen = []

    def respond(request):
        assert request.url == "https://gateway.example/custom/v1/chat/completions"
        assert request.headers["authorization"] == f"Bearer {API_KEY}"
        seen.append(json.loads(request.content))
        return completion({"content": "A closure captures state."})

    mock_endpoint(respond)
    chat = client.create_chat_client(temperature=0.3)

    assert seen == []
    assert chat.request_timeout == 30.0
    assert chat.max_retries == chat.root_client.max_retries == 2
    assert API_KEY not in repr(chat)
    assert chat.invoke("Explain closures.").content == "A closure captures state."
    assert seen[0]["model"] == MODEL
    assert seen[0]["temperature"] == 0.3
    assert "response_format" not in seen[0]


def test_configuration_accepts_http_on_loopback(hosted_settings, monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "http://[::1]:8080/v1")
    assert config.load_llm_config().base_url == "http://[::1]:8080/v1"


def test_environment_selects_native_provider_and_clears_legacy_endpoint(
    isolated_settings, monkeypatch
):
    isolated_settings.write_text(
        f"LLM_PROVIDER=openai_compatible\nLLM_API_KEY={API_KEY}\n"
        f"LLM_BASE_URL={BASE_URL}\nLLM_MODEL={MODEL}\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("LLM_BASE_URL", "")
    monkeypatch.setenv("LLM_MODEL", "gemini-3.5-flash-lite")

    settings = config.load_llm_config()
    assert settings.provider == "gemini"
    assert settings.base_url is None
    assert settings.model == "gemini-3.5-flash-lite"


def test_native_provider_rejects_generic_base_url(hosted_settings, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    with pytest.raises(ValueError, match="Leave LLM_BASE_URL unset or blank"):
        config.load_llm_config()


def test_generic_provider_requires_base_url(hosted_settings, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai_compatible")
    monkeypatch.delenv("LLM_BASE_URL")
    with pytest.raises(ValueError, match="LLM_BASE_URL"):
        config.load_llm_config()


def test_invalid_provider_is_not_echoed(hosted_settings, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", API_KEY)
    with pytest.raises(ValueError, match="LLM_PROVIDER") as error:
        config.load_llm_config()
    assert API_KEY not in str(error.value)


@pytest.mark.parametrize("temperature", [-0.1, 2.1, float("nan")])
def test_invalid_temperature(hosted_settings, temperature):
    with pytest.raises(ValueError, match="temperature"):
        client.create_chat_client(temperature=temperature)


async def test_json_mode_sends_response_format(hosted_settings, mock_endpoint):
    def respond(request):
        assert request.url == f"{BASE_URL}/chat/completions"
        payload = json.loads(request.content)
        assert payload["response_format"] == {"type": "json_object"}
        assert "temperature" not in payload
        return completion({"content": '{"topic": "closures"}'})

    mock_endpoint(respond)
    reply = await client.create_chat_client(json_mode=True).ainvoke("Return a JSON object with a topic.")
    assert json.loads(reply.content) == {"topic": "closures"}


def test_langchain_bind_tools_sends_schema_and_parses_tool_call(hosted_settings, mock_endpoint):
    @tool
    def lookup_topic(topic: str) -> str:
        """Look up a study topic."""
        return topic

    def respond(request):
        payload = json.loads(request.content)
        assert payload["tools"][0]["type"] == "function"
        function = payload["tools"][0]["function"]
        assert function["name"] == "lookup_topic"
        assert function["parameters"]["properties"]["topic"]["type"] == "string"
        if payload["messages"][-1]["role"] == "tool":
            assert payload["messages"][-2]["tool_calls"][0]["id"] == "call_topic"
            assert payload["messages"][-1]["tool_call_id"] == "call_topic"
            assert payload["messages"][-1]["content"] == "closures"
            return completion({"content": "Tool result received."})
        assert payload["tool_choice"] == {"type": "function", "function": {"name": "lookup_topic"}}
        return completion({
            "content": None,
            "tool_calls": [{
                "id": "call_topic",
                "type": "function",
                "function": {"name": "lookup_topic", "arguments": '{"topic": "closures"}'},
            }],
        })

    mock_endpoint(respond)
    chat = client.create_chat_client()
    assert isinstance(chat, ChatOpenAI)
    prompt = HumanMessage("Look up closures.")
    reply = chat.bind_tools([lookup_topic], tool_choice="lookup_topic").invoke([prompt])
    assert reply.tool_calls[0]["name"] == "lookup_topic"
    assert reply.tool_calls[0]["args"] == {"topic": "closures"}
    result = lookup_topic.invoke(reply.tool_calls[0])
    assert isinstance(result, ToolMessage)
    final = chat.bind_tools([lookup_topic], tool_choice="none").invoke([prompt, reply, result])
    assert client.message_text(final) == "Tool result received."


@pytest.mark.parametrize("async_request", [False, True])
async def test_provider_errors_redact_echoed_credentials(hosted_settings, mock_endpoint, caplog, async_request):
    mock_endpoint(lambda request: httpx.Response(
        401,
        headers={"x-request-id": API_KEY},
        json={"error": {"message": f"Invalid API key: {API_KEY}"}},
    ))
    chat = client.create_chat_client()

    with caplog.at_level("DEBUG"), pytest.raises(AuthenticationError) as exc:
        if async_request:
            await chat.ainvoke("Hi")
        else:
            chat.invoke("Hi")

    assert "[REDACTED]" in str(exc.value)
    assert API_KEY not in str(exc.value)
    assert API_KEY not in exc.value.response.text
    assert "authorization" not in exc.value.request.headers
    assert API_KEY not in caplog.text
