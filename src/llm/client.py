"""Construct LangChain chat clients for hosted providers."""

import json

import httpx
from langchain_core.messages import BaseMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

from llm.config import load_llm_config
from llm.gemini import _create_gemini_client


def _redact_error(response: httpx.Response) -> httpx.Response:
    # Compatible endpoints may echo the key in their error responses.
    _, _, key = response.request.headers.get("authorization", "").partition(" ")
    if not key:
        return response

    body = response.text
    redacted = body.replace(json.dumps(key)[1:-1], "[REDACTED]").replace(key, "[REDACTED]")
    headers = [
        (name, value.replace(key, "[REDACTED]"))
        for name, value in response.headers.multi_items()
    ]
    if redacted == body and headers == response.headers.multi_items():
        return response

    # HTTPX has decompressed the original content by the time it exposes .text.
    safe_headers = httpx.Headers(headers)
    safe_headers.pop("content-encoding", None)
    safe_headers.pop("content-length", None)
    return httpx.Response(
        response.status_code,
        headers=safe_headers,
        content=redacted.encode(response.encoding or "utf-8"),
        request=response.request,
        extensions=response.extensions,
    )


class _ChatHTTPClient(httpx.Client):
    def send(self, request: httpx.Request, **kwargs) -> httpx.Response:
        try:
            response = super().send(request, **kwargs)
            if response.is_error:
                response.read()
                return _redact_error(response)
            return response
        finally:
            request.headers.pop("authorization", None)


class _AsyncChatHTTPClient(httpx.AsyncClient):
    async def send(self, request: httpx.Request, **kwargs) -> httpx.Response:
        try:
            response = await super().send(request, **kwargs)
            if response.is_error:
                await response.aread()
                return _redact_error(response)
            return response
        finally:
            request.headers.pop("authorization", None)


def create_chat_client(
    *, json_mode: bool = False, temperature: float | None = None
) -> ChatOpenAI | ChatGoogleGenerativeAI:
    """
    Create a LangChain chat client using the configured hosted endpoint.

    Contract:
        Preconditions: Hosted LLM settings are valid. json_mode opts into
            JSON object output on models that support it. temperature is
            None or a number from 0 to 2 supported by the selected model.
        Postconditions: Client construction sends no request. Requests use
            a 30-second timeout and bounded retries.
        Returns: The configured provider's chat model with invoke and bind_tools.
        Raises: ValueError for invalid settings or temperature. Client
            initialization errors from LangChain or the HTTP client propagate.
    """
    config = load_llm_config()
    if temperature is not None and (
        type(temperature) not in (int, float) or not 0 <= temperature <= 2
    ):
        raise ValueError("temperature must be None or a number from 0 to 2.")

    if config.provider == "gemini":
        return _create_gemini_client(config, json_mode, temperature)

    return ChatOpenAI(
        model=config.model,
        base_url=config.base_url,
        api_key=config.api_key,
        temperature=temperature,
        timeout=30.0,
        max_retries=2,
        metadata={"llm_provider": config.provider, "llm_model": config.model},
        use_responses_api=False,
        model_kwargs={"response_format": {"type": "json_object"}} if json_mode else {},
        http_client=_ChatHTTPClient(),
        http_async_client=_AsyncChatHTTPClient(),
        openai_proxy="",
    )


def message_text(message: BaseMessage) -> str:
    """
    Extract a message's text from a string or structured content blocks.

    Contract:
        Preconditions: message is a LangChain BaseMessage.
        Postconditions: The original message and its metadata are preserved.
        Returns: Its plain text, or an empty string if it contains no text.
        Raises: None for a valid message.
    """
    return str(message.text)
