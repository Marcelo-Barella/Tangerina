import re
from typing import Optional

TIMEOUT = "timeout"
CONNECTION_ERROR = "connection_error"
AUTH_ERROR = "auth_error"
QUOTA_EXCEEDED = "quota_exceeded"
RATE_LIMITED = "rate_limited"
NOT_FOUND = "not_found"
INVALID_REQUEST = "invalid_request"
SERVER_ERROR = "server_error"
INVALID_RESPONSE = "invalid_response"
EMPTY_RESPONSE = "empty_response"
MISSING_KEY = "missing_key"
PROVIDER_ERROR = "provider_error"

PROVIDER_WIDE_ERRORS = frozenset({TIMEOUT, CONNECTION_ERROR, AUTH_ERROR, QUOTA_EXCEEDED})

_STATUS_CLASSES = {
    401: AUTH_ERROR,
    402: QUOTA_EXCEEDED,
    403: AUTH_ERROR,
    404: NOT_FOUND,
    408: TIMEOUT,
    429: RATE_LIMITED,
    504: TIMEOUT,
}
_QUOTA_RE = re.compile(
    r"credits|spending limit|insufficient_quota|exceeded your current quota|billing|余额不足|欠费",
    re.IGNORECASE,
)
_AUTH_RE = re.compile(r"(incorrect|invalid) api[ _-]?key|api[ _-]?key (not valid|expired|is invalid)", re.IGNORECASE)
_RATE_RE = re.compile(r"rate[ _-]?limit|too many requests|resource_exhausted|at capacity", re.IGNORECASE)
_STATUS_RE = re.compile(r"(?:HTTP|Error code:)\s*([1-5]\d\d)\b")
_TIMEOUT_RE = re.compile(r"timeout|timed out|deadline exceeded", re.IGNORECASE)
_CONNECTION_RE = re.compile(
    r"connecterror|connection|connect error|failed to connect|remoteprotocolerror|server disconnected",
    re.IGNORECASE,
)


class ProviderError(RuntimeError):
    def __init__(self, reason: str, message: str, status_code: Optional[int] = None):
        super().__init__(message)
        self.reason = reason
        self.status_code = status_code


def classify_status(status: int, detail: str) -> str:
    if status in (400, 402, 403, 429) and _QUOTA_RE.search(detail):
        return QUOTA_EXCEEDED
    if status == 400 and _AUTH_RE.search(detail):
        return AUTH_ERROR
    if status in _STATUS_CLASSES:
        return _STATUS_CLASSES[status]
    if 400 <= status < 500:
        return INVALID_REQUEST
    if 500 <= status < 600:
        return SERVER_ERROR
    return INVALID_RESPONSE


def classify_body_error(detail: str) -> str:
    if _QUOTA_RE.search(detail):
        return QUOTA_EXCEEDED
    if _RATE_RE.search(detail):
        return RATE_LIMITED
    return SERVER_ERROR


def _status_of(error: BaseException, detail: str) -> Optional[int]:
    for name in ("status_code", "code"):
        status = getattr(error, name, None)
        if isinstance(status, int) and 100 <= status < 600:
            return status
    match = _STATUS_RE.search(detail)
    return int(match.group(1)) if match else None


def classify_error(error: BaseException) -> str:
    if isinstance(error, ProviderError):
        return error.reason
    detail = str(error)
    status = _status_of(error, detail)
    if status is not None:
        return classify_status(status, detail)
    described = f"{type(error).__name__} {detail}"
    if isinstance(error, TimeoutError) or _TIMEOUT_RE.search(described):
        return TIMEOUT
    if isinstance(error, ConnectionError) or _CONNECTION_RE.search(described):
        return CONNECTION_ERROR
    return PROVIDER_ERROR
