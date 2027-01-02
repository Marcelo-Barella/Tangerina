from typing import Dict, List, Optional, Tuple

from chatbot.provider_errors import INVALID_RESPONSE, MISSING_KEY, ProviderError, classify_body_error
from chatbot.xai_config import post_xai_json, xai_api_key_from_env, xai_setting
from features.voice.openai_whisper_api import TRANSCRIPTION_TIMEOUT

DEFAULT_XAI_STT_MODEL = "grok-voice-transcribe-2.0"
DEFAULT_XAI_STT_KEYTERMS = (
    "Tangerina", "toca", "para", "pula", "pausa", "continua", "fila", "sai", "volume",
)
MAX_XAI_STT_KEYTERMS = 100
MAX_XAI_STT_KEYTERM_LENGTH = 50


def xai_stt_keyterms() -> List[str]:
    extra_terms = xai_setting("XAI_STT_EXTRA_KEYTERMS", "").split(",")
    keyterms: Dict[str, str] = {}
    for term in (*DEFAULT_XAI_STT_KEYTERMS, *extra_terms):
        cleaned = term.strip()
        if cleaned and len(cleaned) <= MAX_XAI_STT_KEYTERM_LENGTH:
            keyterms.setdefault(cleaned.casefold(), cleaned)
    return list(keyterms.values())[:MAX_XAI_STT_KEYTERMS]


def transcribe_xai(audio_bytes: bytes, language: Optional[str] = None) -> str:
    api_key = xai_api_key_from_env()
    if not api_key:
        raise ProviderError(MISSING_KEY, "XAI_API_KEY not set for xAI STT")
    fields: List[Tuple[str, str]] = [("model", xai_setting("XAI_STT_MODEL", DEFAULT_XAI_STT_MODEL))]
    if language:
        fields += [("language", language), ("format", "true")]
    fields += [("keyterm", term) for term in xai_stt_keyterms()]
    body = post_xai_json(
        "stt",
        api_key,
        TRANSCRIPTION_TIMEOUT,
        data=fields,
        files={"file": ("audio.wav", audio_bytes, "audio/wav")},
    )
    if body.get("error"):
        raise ProviderError(classify_body_error(str(body["error"])), "xAI /stt returned an error")
    text = body.get("text") or ""
    if not isinstance(text, str):
        raise ProviderError(INVALID_RESPONSE, "xAI /stt returned an unexpected transcript")
    return text.strip()
