"""Construct protected native CrewAI clients from the shared provider settings."""

import json

import httpx
from crewai.llms.base_llm import BaseLLM
from crewai.llms.providers.gemini.completion import GeminiCompletion
from crewai.llms.providers.openai.completion import OpenAICompletion
from crewai.utilities.agent_utils import extract_tool_call_info
from google.genai.errors import APIError
from google.genai.types import HttpOptions, HttpRetryOptions, Part
from openai import AsyncOpenAI, OpenAI
from pydantic import Field, PrivateAttr, model_validator

from llm.client import _AsyncChatHTTPClient, _ChatHTTPClient
from llm.config import load_llm_config
from llm.gemini import _NATIVE_ENDPOINT


def _raise_safe_gemini_error(response: httpx.Response, key: str) -> None:
    try:
        error = response.json().get("error", {})
        message = str(error.get("message", response.reason_phrase))
    except (ValueError, AttributeError):
        message = response.text
    if key:
        message = message.replace(json.dumps(key)[1:-1], "[REDACTED]").replace(key, "[REDACTED]")
    APIError.raise_error(response.status_code, {"error": {"message": message}}, None)


def _redact_gemini_response(response: httpx.Response) -> None:
    key = response.request.headers.pop("x-goog-api-key", "")
    if response.is_error:
        response.read()
        _raise_safe_gemini_error(response, key)


async def _redact_async_gemini_response(response: httpx.Response) -> None:
    key = response.request.headers.pop("x-goog-api-key", "")
    if response.is_error:
        await response.aread()
        _raise_safe_gemini_error(response, key)


class _GeminiRequestAuth(httpx.Auth):
    # Response hooks never run when the transport fails before receiving headers.
    def sync_auth_flow(self, request):
        try:
            yield request
        finally:
            request.headers.pop("x-goog-api-key", None)

    async def async_auth_flow(self, request):
        try:
            yield request
        finally:
            request.headers.pop("x-goog-api-key", None)


class _ProtectedGemini(GeminiCompletion):
    api_key: str | None = Field(default=None, repr=False, exclude=True)
    client_params: dict = Field(default_factory=dict, repr=False, exclude=True)
    _tool_call_parts: dict[str, Part] = PrivateAttr(default_factory=dict)

    def _process_response_with_tools(self, *args, **kwargs):
        result = super()._process_response_with_tools(*args, **kwargs)
        if isinstance(result, list):
            for part in result:
                if isinstance(part, Part) and (info := extract_tool_call_info(part)):
                    self._tool_call_parts[info[0]] = part
        return result

    def _format_messages_for_gemini(self, messages):
        if isinstance(messages, str):
            return super()._format_messages_for_gemini(messages)

        restored = []
        for message in messages:
            calls = message.get("tool_calls") if message.get("role") == "assistant" else None
            if calls and not message.get("raw_tool_call_parts"):
                parts = [self._tool_call_parts.get(call.get("id")) for call in calls]
                if all(part is not None for part in parts):
                    message = {**message, "raw_tool_call_parts": parts}
            restored.append(message)
        return super()._format_messages_for_gemini(restored)


class _ProtectedOpenAI(OpenAICompletion):
    api_key: str | None = Field(default=None, repr=False, exclude=True)
    client_params: dict | None = Field(default=None, repr=False, exclude=True)

    @model_validator(mode="after")
    def _init_clients(self):
        params = self._get_client_params()
        self._client = OpenAI(**params, http_client=_ChatHTTPClient())
        self._async_client = AsyncOpenAI(**params, http_client=_AsyncChatHTTPClient())
        return self


def create_crewai_client() -> BaseLLM:
    """
    Create a native CrewAI adapter for the configured hosted provider.

    Contract:
        Preconditions: The shared hosted LLM settings are valid.
        Postconditions: No request is sent. Provider errors are redacted before
            reaching CrewAI and the API key is excluded from model serialization.
        Returns: A CrewAI BaseLLM backed by the configured provider.
        Raises: ValueError for invalid configuration or client initialization.
    """
    config = load_llm_config()
    key = config.api_key.get_secret_value()
    try:
        if config.provider == "gemini":
            options = HttpOptions(
                base_url=_NATIVE_ENDPOINT,
                timeout=30_000,
                retry_options=HttpRetryOptions(attempts=3),
                httpx_client=httpx.Client(
                    auth=_GeminiRequestAuth(), event_hooks={"response": [_redact_gemini_response]},
                ),
                httpx_async_client=httpx.AsyncClient(
                    auth=_GeminiRequestAuth(),
                    event_hooks={"response": [_redact_async_gemini_response]}
                ),
            )
            return _ProtectedGemini(
                model=config.model,
                provider="gemini",
                api_key=key,
                use_vertexai=False,
                client_params={"http_options": options},
            )
        return _ProtectedOpenAI(
            model=config.model,
            provider="openai",
            base_url=config.base_url,
            api_key=key,
            timeout=30.0,
            max_retries=2,
        )
    except Exception:
        pass
    raise ValueError("Could not initialize the configured CrewAI client.")
