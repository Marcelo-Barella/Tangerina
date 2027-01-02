import subprocess
import tempfile
import threading
from functools import partial
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import discord
import pytest
import requests

from chatbot.model_helper import DEFAULT_PERSONA_FALLBACK, load_tangerina_persona, normalize_context
from chatbot.xai_integration import XAIChatbot
from features.discord.chatbot_reply import should_respond_with_chatbot
from features.tts.http_tts import HttpTTSClient
from features.tts.piper_tts import PiperTTS
from features.voice.openai_whisper_api import transcribe_openai_whisper

pytestmark = pytest.mark.unit


@pytest.fixture
def persona_file(tmp_path, monkeypatch):
    monkeypatch.setattr("chatbot.model_helper.__file__", str(tmp_path / "model_helper.py"))
    return tmp_path / "tangerina_persona.txt"


@pytest.fixture
def temp_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    return tmp_path


@pytest.mark.parametrize("content", ["", "  \n\t"])
def test_empty_persona_falls_back(persona_file, content):
    persona_file.write_text(content, encoding="utf-8")
    assert load_tangerina_persona() == DEFAULT_PERSONA_FALLBACK


def test_custom_persona_is_kept(persona_file):
    persona_file.write_text("Persona própria\n", encoding="utf-8")
    assert load_tangerina_persona() == "Persona própria\n"


def test_context_keeps_assistant_role_only():
    context = [{"role": role, "content": "oi"} for role in ("assistant", "user", "system", "tool")]
    assert [item["role"] for item in normalize_context(context)] == ["assistant", "user", "user", "user"]


async def test_web_search_runs_off_the_event_loop():
    threads = []

    def search(query):
        threads.append(threading.get_ident())
        return {"success": True, "results": []}

    chatbot = XAIChatbot("test-key", web_search_service=SimpleNamespace(search=search))
    assert (await chatbot._call_tool("WebSearch", {"query": "clima"}, {}))["success"]
    assert threads and threads[0] != threading.get_ident()


def _upload_name(audio):
    client = MagicMock()
    client.audio.transcriptions.create.return_value = MagicMock(text="oi")
    transcribe_openai_whisper(client, audio)
    return client.audio.transcriptions.create.call_args.kwargs["file"].name


def test_unnamed_audio_upload_gets_wav_name():
    assert _upload_name(BytesIO(b"RIFF")) == "audio.wav"


def test_named_audio_upload_keeps_its_name(tmp_path):
    path = tmp_path / "clip.mp3"
    path.write_bytes(b"ID3")
    with open(path, "rb") as audio:
        assert _upload_name(audio) == str(path)


def _everyone_message(mentions):
    message = MagicMock(content="@everyone reunião hoje", mention_everyone=True, mentions=mentions, role_mentions=[])
    message.author.bot = False
    return message


@pytest.mark.parametrize("mentioned_id, expected", [(None, False), (2, False), (1, True)])
def test_everyone_mention_requires_direct_mention(mentioned_id, expected):
    bot_user = SimpleNamespace(id=1)
    bot_user.mentioned_in = partial(discord.ClientUser.mentioned_in, bot_user)
    mentions = [SimpleNamespace(id=mentioned_id)] if mentioned_id else []
    assert should_respond_with_chatbot(_everyone_message(mentions), bot_user) is expected


@pytest.mark.parametrize("error", [
    requests.exceptions.Timeout(),
    requests.exceptions.ConnectionError(),
    requests.exceptions.ChunkedEncodingError(),
])
def test_http_tts_removes_temp_file_on_request_error(temp_dir, error):
    with patch("features.tts.http_tts.requests.post", side_effect=error), pytest.raises(RuntimeError):
        HttpTTSClient("http://piper:5001", 1, "Piper").generate_speech("oi")
    assert not list(temp_dir.iterdir())


def test_piper_removes_temp_file_on_timeout(temp_dir, monkeypatch):
    monkeypatch.delenv("PIPER_API_URL", raising=False)
    piper = PiperTTS(model_path="voice.onnx", piper_bin="piper")
    with patch("features.tts.piper_tts.subprocess.run", side_effect=subprocess.TimeoutExpired("piper", 30)):
        with pytest.raises(RuntimeError, match="timed out"):
            piper.generate_speech("oi")
    assert not list(temp_dir.iterdir())
