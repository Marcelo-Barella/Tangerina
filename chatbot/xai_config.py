import os
import re
from typing import Any, Optional

import requests

from chatbot.provider_errors import (
    CONNECTION_ERROR,
    INVALID_REQUEST,
    INVALID_RESPONSE,
    TIMEOUT,
    ProviderError,
    classify_status,
)

XAI_PROVIDER = "xai"
XAI_PROVIDER_ALIASES = frozenset({XAI_PROVIDER, "grok"})
DEFAULT_XAI_BASE_URL = "https://api.x.ai/v1"
ERROR_DETAIL_LIMIT = 200

_PLACEHOLDER_KEY_RE = re.compile(
    r"^(<.*>|\[.*\]|x+|xai-x+|(xai[-_])?(your|my)[-_].*|.*[-_]here|"
    r"(xai[-_])?(placeholder|changeme|change[-_]me|replace[-_]?me).*|none|null)$",
    re.IGNORECASE,
)


def is_xai_provider(provider: Optional[str]) -> bool:
    return (provider or "").strip().lower() in XAI_PROVIDER_ALIASES


def usable_api_key(value: Optional[str]) -> Optional[str]:
    key = (value or "").strip()
    if not key or _PLACEHOLDER_KEY_RE.match(key):
        return None
    return key


def xai_api_key_from_env() -> Optional[str]:
    return usable_api_key(os.getenv("XAI_API_KEY"))


def xai_setting(name: str, default: str) -> str:
    return (os.getenv(name) or "").strip() or default


def xai_endpoint(path: str) -> str:
    base_url = xai_setting("XAI_BASE_URL", DEFAULT_XAI_BASE_URL).rstrip("/")
    return f"{base_url}/{path}"


def post_xai(path: str, api_key: str, timeout: float, **payload: Any) -> requests.Response:
    try:
        response = requests.post(
            xai_endpoint(path),
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
            **payload,
        )
    except requests.exceptions.RequestException as error:
        raise ProviderError(
            _transport_reason(error), f"xAI /{path} request failed: {type(error).__name__}"
        ) from None
    if response.status_code != 200:
        body = response.text.replace(api_key, "***")
        raise ProviderError(
            classify_status(response.status_code, body),
            f"xAI /{path} error: HTTP {response.status_code} - {body[:ERROR_DETAIL_LIMIT]}",
            response.status_code,
        )
    return response


def _transport_reason(error: requests.exceptions.RequestException) -> str:
    if isinstance(error, requests.exceptions.Timeout):
        return TIMEOUT
    if isinstance(error, (requests.exceptions.ConnectionError, requests.exceptions.ChunkedEncodingError)):
        return CONNECTION_ERROR
    if isinstance(error, requests.exceptions.ContentDecodingError):
        return INVALID_RESPONSE
    return INVALID_REQUEST


def post_xai_json(path: str, api_key: str, timeout: float, **payload: Any) -> dict:
    response = post_xai(path, api_key, timeout, **payload)
    try:
        body = response.json()
    except ValueError:
        raise ProviderError(INVALID_RESPONSE, f"xAI /{path} returned invalid JSON") from None
    if not isinstance(body, dict):
        raise ProviderError(INVALID_RESPONSE, f"xAI /{path} returned an unexpected response")
    return body


def xai_fallback_reason(env_name: str) -> Optional[str]:
    if is_xai_provider(os.getenv(env_name)) and not xai_api_key_from_env():
        return "missing_key"
    return None
