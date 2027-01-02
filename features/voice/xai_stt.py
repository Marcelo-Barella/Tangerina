from typing import Dict, Optional

from chatbot.xai_config import post_xai_json, xai_api_key_from_env, xai_setting
from features.voice.openai_whisper_api import TRANSCRIPTION_TIMEOUT

DEFAULT_XAI_STT_MODEL = "grok-voice-transcribe-2.0"


def transcribe_xai(audio_bytes: bytes, language: Optional[str] = None) -> str:
    api_key = xai_api_key_from_env()
    if not api_key:
        raise RuntimeError("XAI_API_KEY not set for xAI STT")
    fields: Dict[str, str] = {"model": xai_setting("XAI_STT_MODEL", DEFAULT_XAI_STT_MODEL)}
    if language:
        fields["language"] = language
        fields["format"] = "true"
    body = post_xai_json(
        "stt",
        api_key,
        TRANSCRIPTION_TIMEOUT,
        data=fields,
        files={"file": ("audio.wav", audio_bytes, "audio/wav")},
    )
    return (body.get("text") or "").strip()
