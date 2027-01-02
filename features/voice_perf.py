import io
import logging
import os
import re
import sys
import time
import uuid
import wave
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Union

from features.voice.openai_whisper_api import SIDECAR_OPENAI_API, WHISPER_API_MODEL, whisper_sidecar_provider

LOG_PREFIX = "[voice-perf]"
UTTERANCE_ID_HEADER = "X-Utterance-Id"
SIDECAR_MODEL_HEADER = "X-Voice-Model"
MISSING_VALUE = "none"
REDACTED_VALUE = "redacted"
MAX_VALUE_LENGTH = 64
MIN_SECRET_LENGTH = 8
WAV_HEADER_LIMIT = 4096

_UNSAFE_CHARS_RE = re.compile(r"[^A-Za-z0-9._:/,+-]")
_UTTERANCE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_SECRET_ENV_RE = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD)$")
_SECRET_VALUE_RE = re.compile(r"(bearer|authorization|api[_-]?key|(^|[^a-z])(sk|xai)-[A-Za-z0-9_-]{8,}|AIza[A-Za-z0-9_-]{10,})", re.IGNORECASE)
_HTTP_STATUS_RE = re.compile(r"(?:HTTP|Error code:)\s*([1-5]\d\d)\b")

logger = logging.getLogger("voice_perf")
logger.setLevel(logging.INFO)

_utterance_id: ContextVar[Optional[str]] = ContextVar("utterance_id", default=None)
_active_stage: ContextVar[Optional["VoiceStage"]] = ContextVar("voice_stage", default=None)


def new_utterance_id() -> str:
    return uuid.uuid4().hex[:12]


@contextmanager
def utterance_scope(utterance_id: Optional[str] = None) -> Iterator[str]:
    valid_id = utterance_id if utterance_id and _UTTERANCE_ID_RE.match(utterance_id) else new_utterance_id()
    token = _utterance_id.set(valid_id)
    try:
        yield valid_id
    finally:
        _utterance_id.reset(token)


def current_utterance_id() -> Optional[str]:
    return _utterance_id.get()


def utterance_headers(utterance_id: Optional[str] = None) -> Dict[str, str]:
    utterance_id = utterance_id or _utterance_id.get()
    return {UTTERANCE_ID_HEADER: utterance_id} if utterance_id else {}


def _contains_secret(value: str) -> bool:
    if _SECRET_VALUE_RE.search(value):
        return True
    for name, secret in os.environ.items():
        secret = secret.strip()
        if len(secret) >= MIN_SECRET_LENGTH and _SECRET_ENV_RE.search(name) and secret in value:
            return True
    return False


def _format_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if not isinstance(value, str) or not value:
        return MISSING_VALUE
    if _contains_secret(value):
        return REDACTED_VALUE
    return _UNSAFE_CHARS_RE.sub("_", value)[:MAX_VALUE_LENGTH]


def short_error(error: Union[BaseException, str]) -> str:
    if isinstance(error, str):
        return error
    name = type(error).__name__
    message = str(error)
    status = getattr(error, "status_code", None)
    if isinstance(status, int):
        return f"http_{status}"
    match = _HTTP_STATUS_RE.search(message)
    if match:
        return f"http_{match.group(1)}"
    lowered = f"{name} {message}".lower()
    if "timeout" in lowered or "timed out" in lowered:
        return "timeout"
    if "connection" in lowered or "connecterror" in lowered or "failed to connect" in lowered or "cannot connect" in lowered:
        return "connection_error"
    return name


def _stream_duration_ms(stream: Any) -> int:
    position = stream.tell()
    try:
        header = io.BytesIO(stream.read(WAV_HEADER_LIMIT))
        size = stream.seek(0, io.SEEK_END) - position
    finally:
        stream.seek(position)
    with wave.open(header, "rb") as wav_file:
        frame_size = wav_file.getnchannels() * wav_file.getsampwidth()
        frames = min(wav_file.getnframes(), (size - header.tell()) // frame_size)
        return round(frames * 1000 / wav_file.getframerate())


def wav_duration_ms(source: Any) -> Optional[int]:
    try:
        if isinstance(source, str):
            with open(source, "rb") as handle:
                return _stream_duration_ms(handle)
        if isinstance(source, bytes):
            return _stream_duration_ms(io.BytesIO(source))
        return _stream_duration_ms(source)
    except Exception:
        return None


def _emit(line: str) -> None:
    if logger.hasHandlers():
        logger.info(line)
    else:
        print(line, file=sys.stderr, flush=True)


class VoiceStage:
    def __init__(
        self,
        stage: str,
        provider: str,
        model: Optional[str] = None,
        audio_in_ms: Optional[int] = None,
        text: Optional[str] = None,
        fallback_reason: Optional[str] = None,
        component: Optional[str] = None,
    ):
        self.utterance_id = _utterance_id.get() or new_utterance_id()
        self.stage = stage
        self.provider = provider
        self.model = model
        self.audio_in_ms = audio_in_ms
        self.audio_out_ms: Optional[int] = None
        self.text_len = 0
        self.fallback_reasons: List[str] = []
        self.error: Optional[str] = None
        self.component = component
        self.started_at = time.perf_counter()
        self.set_text(text)
        if fallback_reason:
            self.mark_fallback(fallback_reason)

    def set_text(self, text: Any) -> None:
        self.text_len = len(text) if isinstance(text, str) else 0

    def mark_fallback(self, reason: str) -> None:
        if reason not in self.fallback_reasons:
            self.fallback_reasons.append(reason)

    def fail(self, error: Union[BaseException, str]) -> None:
        self.error = short_error(error)

    def finish(self, error: Optional[Union[BaseException, str]] = None) -> None:
        if error is not None:
            self.fail(error)
        fields: Dict[str, Any] = {"utterance_id": self.utterance_id, "stage": self.stage}
        if self.component:
            fields["component"] = self.component
        fields.update({"provider": self.provider, "model": self.model, "audio_in_ms": self.audio_in_ms})
        if self.stage == "tts":
            fields["audio_out_ms"] = self.audio_out_ms
        fields.update({
            "latency_ms": round((time.perf_counter() - self.started_at) * 1000),
            "text_len": self.text_len,
            "fallback": bool(self.fallback_reasons),
            "fallback_reason": ",".join(self.fallback_reasons),
            "error": self.error,
            "ok": self.error is None,
        })
        _emit(" ".join([LOG_PREFIX, *(f"{key}={_format_value(value)}" for key, value in fields.items())]))


@contextmanager
def voice_stage(stage: str, provider: str, model: Optional[str] = None, **fields: Any) -> Iterator[VoiceStage]:
    perf = VoiceStage(stage, provider, model, **fields)
    id_token = _utterance_id.set(perf.utterance_id)
    stage_token = _active_stage.set(perf)
    try:
        yield perf
    except BaseException as error:
        perf.fail(error)
        raise
    finally:
        _active_stage.reset(stage_token)
        _utterance_id.reset(id_token)
        perf.finish()


def record_provider_fallback(provider: str, model: Optional[str], reason: str) -> None:
    perf = _active_stage.get()
    if perf:
        perf.provider = provider
        perf.model = model
        perf.mark_fallback(reason)


def record_error(error: Union[BaseException, str]) -> None:
    perf = _active_stage.get()
    if perf:
        perf.fail(error)


def record_model(model: str, fallback: bool) -> None:
    perf = _active_stage.get()
    if perf:
        perf.model = model
        if fallback:
            perf.mark_fallback("model_error")


def sidecar_model_header(model: str) -> str:
    return _format_value(model)


def apply_sidecar_model(perf: Optional[VoiceStage], headers: Any) -> None:
    if not perf:
        return
    model = headers.get(SIDECAR_MODEL_HEADER)
    if isinstance(model, str) and model:
        perf.model = model


def record_sidecar_model(headers: Any) -> None:
    apply_sidecar_model(_active_stage.get(), headers)


def whisper_sidecar_model() -> str:
    if whisper_sidecar_provider() == SIDECAR_OPENAI_API:
        return WHISPER_API_MODEL
    return os.getenv("WHISPER_MODEL", "base")


def tts_model(provider: str, client: Any) -> Optional[str]:
    if provider == "xai":
        return getattr(client, "voice", None)
    if provider == "omnivoice":
        return os.getenv("OMNIVOICE_MODEL", "k2-fsa/OmniVoice")
    model_path = getattr(client, "model_path", None)
    if not isinstance(model_path, str):
        model_path = os.getenv("PIPER_MODEL_PATH") or "pt_BR-faber-medium.onnx"
    return Path(model_path).stem
