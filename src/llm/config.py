"""Read hosted LLM settings when a caller requests them."""

import os
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import dotenv_values
from pydantic import SecretStr


_ENV_FILE = Path(__file__).resolve().parents[2] / ".env"
_SETTING_NAMES = ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL")
_DEFAULT_PROVIDER = "openai_compatible"


@dataclass(frozen=True)
class LLMConfig:
    """Validated settings for a hosted LLM provider."""

    api_key: SecretStr = field(repr=False)
    base_url: str | None
    model: str
    provider: str = _DEFAULT_PROVIDER


def _validate_base_url(base_url: str) -> None:
    error = (
        "LLM_BASE_URL must be an absolute HTTPS URL without credentials, "
        "a query, or a fragment. HTTP is allowed for localhost, 127.0.0.1, and ::1."
    )
    try:
        url = urlsplit(base_url)
        port = url.port
    except ValueError:
        raise ValueError(error) from None

    if (
        not url.hostname
        or url.username is not None
        or port == 0
        or any(char.isspace() or not char.isprintable() for char in base_url)
        or any(char in base_url for char in "?#\\")
        or (
            url.scheme != "https"
            and not (url.scheme == "http" and url.hostname in {"localhost", "127.0.0.1", "::1"})
        )
    ):
        raise ValueError(error)


def load_llm_config() -> LLMConfig:
    """
    Read the hosted LLM settings from the environment and project .env file.

    Contract:
        Preconditions: Set LLM_API_KEY and LLM_MODEL in the environment
            or the project-root .env file. LLM_PROVIDER defaults to
            openai_compatible. Set LLM_BASE_URL for openai_compatible
            and leave it unset or blank for gemini.
        Postconditions: Process variables take precedence over file values.
            The process environment is unchanged and no request is sent.
        Returns: An immutable LLMConfig with a masked credential.
        Raises: ValueError if a setting is missing or invalid, or the .env
            file cannot be read. Errors omit the supplied values.
    """
    try:
        file_values = dotenv_values(_ENV_FILE, interpolate=False)
    except (OSError, UnicodeError):
        raise ValueError("Could not read the project .env file.") from None

    file_provider = file_values.get("LLM_PROVIDER", _DEFAULT_PROVIDER)
    provider = (os.environ.get("LLM_PROVIDER", file_provider) or "").strip()
    if provider not in (_DEFAULT_PROVIDER, "gemini"):
        raise ValueError("LLM_PROVIDER must be gemini or openai_compatible.")

    values = {
        name: (os.environ.get(name, file_values.get(name)) or "").strip()
        for name in _SETTING_NAMES
    }
    required = _SETTING_NAMES if provider == _DEFAULT_PROVIDER else ("LLM_API_KEY", "LLM_MODEL")
    missing = [name for name in required if not values[name]]
    if missing:
        raise ValueError(
            f"Set these hosted LLM settings in .env or the environment: {', '.join(missing)}."
        )

    api_key, base_url, model = (values[name] for name in _SETTING_NAMES)
    if not api_key.isascii() or not api_key.isprintable() or any(c.isspace() for c in api_key):
        raise ValueError("LLM_API_KEY must be a single printable ASCII token.")
    if provider == _DEFAULT_PROVIDER:
        _validate_base_url(base_url)
    elif base_url:
        raise ValueError("Leave LLM_BASE_URL unset or blank for gemini. It uses the native endpoint.")
    if not model.isprintable() or any(char.isspace() for char in model):
        raise ValueError("LLM_MODEL must be a single model ID without whitespace.")

    return LLMConfig(
        api_key=SecretStr(api_key),
        base_url=base_url or None,
        model=model,
        provider=provider,
    )
