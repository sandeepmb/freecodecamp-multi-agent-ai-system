"""Native Gemini Developer API integration for the shared factory."""

import json
import os

import httpx
from google.genai.errors import APIError
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import SecretStr
from tenacity import AsyncRetrying, Retrying, retry_if_exception, stop_after_attempt, wait_exponential

from llm.config import LLMConfig


_NATIVE_ENDPOINT = "https://generativelanguage.googleapis.com"
_RETRIABLE_CODES = {408, 429, 500, 502, 503, 504}
_SIGNATURE_BYPASS = "skip_thought_signature_validator"


class _GeminiRequestError(RuntimeError):
    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


def _sanitized_error(error: Exception, api_key: SecretStr) -> _GeminiRequestError | None:
    source = error if isinstance(error, APIError) else error.__cause__
    key = api_key.get_secret_value()
    message = str(error)
    # Even an error with a safe message may carry authenticated request headers.
    if isinstance(source, APIError):
        status_code = source.code
        message = f"Gemini HTTP {status_code}: {source.message or source.status or message}"
    elif isinstance(error, httpx.RequestError) or key in message:
        status_code = None
    else:
        return None
    message = message.replace(json.dumps(key)[1:-1], "[REDACTED]").replace(key, "[REDACTED]")
    return _GeminiRequestError(message, status_code)


def _can_retry(error: BaseException) -> bool:
    return isinstance(error, _GeminiRequestError) and error.status_code in _RETRIABLE_CODES


_RETRY_OPTIONS = {
    "retry": retry_if_exception(_can_retry),
    "stop": stop_after_attempt(3),
    "wait": wait_exponential(multiplier=0.5, max=2),
    "reraise": True,
}


class _GeminiChatModel(ChatGoogleGenerativeAI):
    def _prepare_request(self, *args, **kwargs):
        request = super()._prepare_request(*args, **kwargs)
        # The pinned adapter inserts a validation bypass if it lost a signature.
        # Reject that history locally rather than sending fabricated metadata.
        for content in request["contents"]:
            for part in content.parts or ():
                if part.thought_signature in (_SIGNATURE_BYPASS, _SIGNATURE_BYPASS.encode()):
                    raise ValueError("Gemini tool history must retain the model's original AIMessage.")
        return request

    def _generate(self, *args, **kwargs):
        for attempt in Retrying(**_RETRY_OPTIONS):
            with attempt:
                try:
                    return super()._generate(*args, **kwargs)
                except Exception as error:
                    safe_error = _sanitized_error(error, self.google_api_key)
                    if safe_error is None:
                        raise
                # Raising after the handler drops the authenticated request from the chain.
                raise safe_error

    async def _agenerate(self, *args, **kwargs):
        async for attempt in AsyncRetrying(**_RETRY_OPTIONS):
            with attempt:
                try:
                    return await super()._agenerate(*args, **kwargs)
                except Exception as error:
                    safe_error = _sanitized_error(error, self.google_api_key)
                    if safe_error is None:
                        raise
                raise safe_error

    def _stream(self, *args, **kwargs):
        try:
            yield from super()._stream(*args, **kwargs)
            return
        except Exception as error:
            safe_error = _sanitized_error(error, self.google_api_key)
            if safe_error is None:
                raise
        raise safe_error

    async def _astream(self, *args, **kwargs):
        try:
            async for chunk in super()._astream(*args, **kwargs):
                yield chunk
            return
        except Exception as error:
            safe_error = _sanitized_error(error, self.google_api_key)
            if safe_error is None:
                raise
        raise safe_error


def _create_gemini_client(
    config: LLMConfig, json_mode: bool, temperature: float | None
) -> ChatGoogleGenerativeAI:
    # The underlying SDK still reads this flag even when LangChain uses vertexai=False.
    if os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "").lower() in {"true", "1"}:
        raise ValueError("Unset GOOGLE_GENAI_USE_VERTEXAI to use the Gemini Developer API.")

    try:
        return _GeminiChatModel(
            model=config.model,
            api_key=config.api_key,
            vertexai=False,
            base_url=_NATIVE_ENDPOINT,
            temperature=temperature,
            timeout=30.0,
            # One SDK attempt prevents raw retry errors from being logged.
            max_retries=1,
            metadata={"llm_provider": config.provider, "llm_model": config.model},
            response_mime_type="application/json" if json_mode else None,
            # Gemini can return an empty object for a bare object schema.
            response_schema={"type": "object", "additionalProperties": True} if json_mode else None,
            client_args={"follow_redirects": False},
        )
    except Exception as error:
        safe_error = _sanitized_error(error, config.api_key)
        if safe_error is None:
            raise
    raise safe_error
