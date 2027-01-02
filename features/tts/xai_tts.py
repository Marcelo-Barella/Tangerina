from typing import Optional

from chatbot.xai_config import post_xai, xai_setting
from features.tts.http_tts import ensure_output_path

DEFAULT_XAI_TTS_VOICE = "eve"
XAI_TTS_LANGUAGE = "pt-BR"
XAI_TTS_TIMEOUT = 30.0


class XAITTSClient:
    def __init__(self, api_key: str):
        self.api_key = api_key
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
            raise RuntimeError("Received empty audio from xAI TTS API")
        path = ensure_output_path(output_path)
        with open(path, "wb") as handle:
            handle.write(response.content)
        return path
