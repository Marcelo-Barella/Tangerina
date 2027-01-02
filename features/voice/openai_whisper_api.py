import os
from typing import BinaryIO, Optional

WHISPER_API_MODEL = "whisper-1"
SIDECAR_LOCAL = "local"
SIDECAR_OPENAI_API = "openai-api"
SIDECAR_PROVIDERS = (SIDECAR_LOCAL, SIDECAR_OPENAI_API)


def whisper_sidecar_provider() -> str:
    return (os.getenv("WHISPER_SIDECAR_PROVIDER") or "").strip().lower() or SIDECAR_LOCAL


def whisper_transcription_timeout() -> float:
    return float(os.getenv("WHISPER_TRANSCRIPTION_TIMEOUT", "30"))


TRANSCRIPTION_TIMEOUT = whisper_transcription_timeout()
DEFAULT_WHISPER_LANGUAGE = os.getenv("WHISPER_LANGUAGE", "pt")


def build_openai_whisper_client(api_key: str, timeout: float = TRANSCRIPTION_TIMEOUT):
    from openai import OpenAI

    return OpenAI(api_key=api_key, timeout=timeout)


def transcribe_openai_whisper(
    client,
    audio_file: BinaryIO,
    *,
    language: Optional[str] = None,
    prompt: Optional[str] = None,
) -> str:
    if not getattr(audio_file, "name", None):
        audio_file.name = "audio.wav"
    kwargs = {"model": WHISPER_API_MODEL, "file": audio_file}
    if language:
        kwargs["language"] = language
    if prompt:
        kwargs["prompt"] = prompt
    result = client.audio.transcriptions.create(**kwargs)
    return (result.text or "").strip()
