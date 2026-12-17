"""Native Gemini adapter tests."""

import json

import httpx
import pytest
from google.genai.errors import APIError
from google.genai.types import HttpOptions, HttpRetryOptions
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from pydantic import Field

from llm import config
from llm.client import create_chat_client, message_text
from llm.gemini import _GeminiRequestError


API_KEY = "fake-gemini-offline-test-key"
MODEL = "gemini-3.5-flash-lite"
SIGNATURE = "b2ZmbGluZS1zaWduYXR1cmU="
CATALOG_ID = "RM-7259"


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


@pytest.fixture
def native_endpoint(monkeypatch):
    def install(*responses):
        received = []
        responses = iter(responses)

        def respond(transport, request):
            assert request.url.host == "generativelanguage.googleapis.com"
            assert request.url.path.endswith(f"/models/{MODEL}:generateContent")
            assert request.headers["x-goog-api-key"] == API_KEY
            received.append(json.loads(request.content))
            return next(responses)

        monkeypatch.setattr(httpx.HTTPTransport, "handle_request", respond)
        return received

    return install


def _candidate(*parts):
    return httpx.Response(200, json={
        "modelVersion": MODEL,
        "candidates": [{"content": {"role": "model", "parts": parts}, "finishReason": "STOP"}],
    })


def _tool_candidate():
    return _candidate({
        "functionCall": {"name": "lookup_topic", "args": {"topic": "closures"}},
        "thoughtSignature": SIGNATURE,
    })


@tool("lookup_topic")
def _lookup_topic(topic: str) -> str:
    """Return the catalog reference for a study topic."""
    assert topic == "closures"
    return CATALOG_ID


def test_switches_adapters_using_only_environment(native_settings, monkeypatch):
    native = create_chat_client()
    monkeypatch.setenv("LLM_PROVIDER", "openai_compatible")
    monkeypatch.setenv("LLM_BASE_URL", "https://gateway.example/tenant/v1")
    monkeypatch.setenv("LLM_MODEL", "custom-model")
    compatible = create_chat_client()

    assert isinstance(native, ChatGoogleGenerativeAI)
    assert isinstance(compatible, ChatOpenAI)
    assert compatible.openai_api_base == "https://gateway.example/tenant/v1"
    assert compatible.model_name == "custom-model"


def test_native_json_mode_on_the_wire(native_settings, native_endpoint):
    requests = native_endpoint(_candidate({"text": '{"topic": "closures"}'}))
    reply = create_chat_client(json_mode=True).invoke("Return a JSON object with a topic.")

    assert json.loads(message_text(reply)) == {"topic": "closures"}
    generation_config = requests[0]["generationConfig"]
    assert generation_config["responseMimeType"] == "application/json"
    assert generation_config["responseJsonSchema"] == {
        "type": "object", "additionalProperties": True,
    }


def test_gemini_round_trip_preserves_provider_signature(native_settings, native_endpoint):
    requests = native_endpoint(_tool_candidate(), _candidate({"text": CATALOG_ID}))
    prompt = HumanMessage("Look up closures.")
    chat = create_chat_client()
    assistant = chat.bind_tools([_lookup_topic], tool_choice=_lookup_topic.name).invoke([prompt])
    assert assistant.tool_calls[0]["name"] == "lookup_topic"
    call = assistant.tool_calls[0]
    assert assistant.additional_kwargs["__gemini_function_call_thought_signatures__"][call["id"]] == SIGNATURE
    result = _lookup_topic.invoke(call)
    assert isinstance(result, ToolMessage)
    assert result.tool_call_id == call["id"]

    final = chat.bind_tools([_lookup_topic], tool_choice="none").invoke([prompt, assistant, result])
    assert message_text(final) == CATALOG_ID
    assert requests[0]["tools"][0]["functionDeclarations"][0]["name"] == "lookup_topic"
    model_content, tool_content = requests[1]["contents"][1:]
    assert model_content["parts"][0]["thoughtSignature"] == SIGNATURE
    function_response = tool_content["parts"][0]["functionResponse"]
    assert function_response["name"] == "lookup_topic"
    assert CATALOG_ID in json.dumps(function_response["response"])


def test_gemini_refuses_history_missing_a_signature(native_settings, native_endpoint):
    requests = native_endpoint(_tool_candidate())
    chat = create_chat_client().bind_tools([_lookup_topic])
    prompt = HumanMessage("Look up closures.")
    assistant = chat.invoke([prompt])
    result = _lookup_topic.invoke(assistant.tool_calls[0])
    rebuilt = AIMessage(content="", tool_calls=assistant.tool_calls)

    with pytest.raises(ValueError, match="original AIMessage"):
        chat.invoke([prompt, rebuilt, result])
    assert len(requests) == 1


def test_native_retry_redacts_echoed_credentials(native_settings, native_endpoint, caplog):
    requests = native_endpoint(*[
        httpx.Response(429, json={
            "error": {"code": 429, "message": f"Quota exhausted for {API_KEY}"},
        })
        for _ in range(3)
    ])
    with caplog.at_level("DEBUG"), pytest.raises(_GeminiRequestError, match="HTTP 429") as error:
        create_chat_client().invoke("Hi")

    assert len(requests) == 3
    assert "[REDACTED]" in str(error.value)
    assert API_KEY not in str(error.value)
    assert API_KEY not in caplog.text
    assert error.value.__cause__ is None
    assert error.value.__context__ is None


@pytest.fixture
def masked_crewai_adapter():
    from crewai.llms.providers.gemini.completion import GeminiCompletion

    class MaskedGeminiCompletion(GeminiCompletion):
        api_key: str | None = Field(default=None, repr=False, exclude=True)
        client_params: dict = Field(default_factory=dict, repr=False, exclude=True)

    def redact_provider_error(response):
        if response.is_error:
            message = response.read().decode().replace(API_KEY, "[REDACTED]")
            APIError.raise_error(response.status_code, {"error": {"message": message}}, None)

    options = HttpOptions(
        timeout=30_000,
        retry_options=HttpRetryOptions(attempts=1),
        client_args={"follow_redirects": False, "event_hooks": {"response": [redact_provider_error]}},
    )
    return MaskedGeminiCompletion(
        model=MODEL,
        api_key=API_KEY,
        use_vertexai=False,
        client_params={"http_options": options},
    )


def test_crewai_native_round_trip_with_masked_adapter(native_endpoint, masked_crewai_adapter):
    from langchain_core.utils.function_calling import convert_to_openai_tool

    requests = native_endpoint(_tool_candidate(), _candidate({"text": CATALOG_ID}))
    chat = masked_crewai_adapter
    assert API_KEY not in repr(chat)
    assert API_KEY not in chat.model_dump_json()

    messages = [{"role": "user", "content": "Look up closures."}]
    tools = [convert_to_openai_tool(_lookup_topic)]
    raw_parts = chat.call(messages, tools=tools)
    part = raw_parts[0]
    assert part.function_call.name == "lookup_topic"
    assert part.thought_signature
    result = _lookup_topic.invoke(dict(part.function_call.args))
    messages += [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": part.function_call.name}}],
            "raw_tool_call_parts": raw_parts,
        },
        {
            "role": "tool", "content": result,
            "name": part.function_call.name, "tool_call_id": "call_topic",
        },
    ]
    assert chat.call(messages, tools=tools) == CATALOG_ID
    assert requests[1]["contents"][1]["parts"][0]["thoughtSignature"] == SIGNATURE
    assert CATALOG_ID in json.dumps(requests[1]["contents"][2]["parts"][0]["functionResponse"])


def test_crewai_error_redaction_precedes_logging(
    native_endpoint, masked_crewai_adapter, caplog, monkeypatch
):
    requests = native_endpoint(httpx.Response(401, json={"error": {"message": f"Bad key {API_KEY}"}}))
    emitted = []
    monkeypatch.setattr(
        type(masked_crewai_adapter), "_emit_call_failed_event",
        lambda self, **event: emitted.append(event["error"]),
    )

    with caplog.at_level("DEBUG"), pytest.raises(APIError) as error:
        masked_crewai_adapter.call("Hi")

    assert len(requests) == 1
    assert error.value.code == 401
    assert error.value.response is None
    assert "[REDACTED]" in str(error.value)
    assert API_KEY not in str(error.value)
    assert API_KEY not in caplog.text
    assert len(emitted) == 1
    assert "[REDACTED]" in emitted[0]
    assert API_KEY not in emitted[0]
