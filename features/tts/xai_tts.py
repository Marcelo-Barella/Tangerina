import struct
from typing import Any, Optional

from chatbot.provider_errors import INVALID_RESPONSE, ProviderError
from chatbot.xai_config import post_xai, xai_setting
from features.tts.http_tts import ensure_output_path

DEFAULT_XAI_TTS_VOICE = "eve"
XAI_TTS_LANGUAGE = "pt-BR"
XAI_TTS_TIMEOUT = 30.0


def normalize_wav_header(audio: bytes) -> bytes:
    if audio[:4] != b"RIFF" or audio[8:12] != b"WAVE":
        return audio
    offset = 12
    while offset + 8 <= len(audio):
        chunk_id, declared = struct.unpack_from("<4sI", audio, offset)
        available = len(audio) - offset - 8
        if chunk_id == b"data":
            if 0 < declared <= available:
                return audio
            fixed = bytearray(audio)
            struct.pack_into("<I", fixed, 4, len(audio) - 8)
            struct.pack_into("<I", fixed, offset + 4, available)
            return bytes(fixed)
        offset += 8 + declared + (declared & 1)
    return audio


class XAITTSClient:
    def __init__(self, api_key: str, fallback_client: Optional[Any] = None):
        self.api_key = api_key
        self.fallback_client = fallback_client
        self.voice = xai_setting("XAI_TTS_VOICE", DEFAULT_XAI_TTS_VOICE)

    def generate_speech(self, text: str, output_path: Optional[str] = None) -> str:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")
        response = post_xai(
            "tts",
            self.api_key,
            XAI_TTS_TIMEOUT,
            json={
                "text": text,
                "voice_id": self.voice,
                "language": XAI_TTS_LANGUAGE,
                "output_format": {"codec": "wav"},
            },
        )
        if not response.content:
            raise ProviderError(INVALID_RESPONSE, "Received empty audio from xAI TTS API")
        if response.content[:4] != b"RIFF":
            raise ProviderError(INVALID_RESPONSE, "Received non-WAV audio from xAI TTS API")
        path = ensure_output_path(output_path)
        with open(path, "wb") as handle:
            handle.write(normalize_wav_header(response.content))
        return path
