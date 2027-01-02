import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import discord
from discord.ext.voice_recv import VoiceRecvClient
import pytest
import requests

from chatbot.model_helper import DEFAULT_PERSONA_FALLBACK, load_tangerina_persona, normalize_context
from chatbot.web_search_service import TavilyWebSearchService
from chatbot.xai_integration import XAIChatbot
from features.discord.chatbot_reply import should_respond_with_chatbot
from features.music.music_bot import stop_playback
from features.music.music_service import MusicService
from features.tts.http_tts import HttpTTSClient
from features.tts.piper_tts import PiperTTS
from features.tts.tts_handler import _play_tts_with_mixing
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


def test_concurrent_web_searches_do_not_overlap():
    active = []
    peak = []

    def search(query, max_results):
        active.append(query)
        peak.append(len(active))
        time.sleep(0.02)
        active.remove(query)
        return {"results": []}

    with patch("chatbot.web_search_service.TavilyClient") as client:
        client.return_value.search.side_effect = search
        service = TavilyWebSearchService("test-key")
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(service.search, ["a", "b", "c", "d"]))
    assert all(result["success"] for result in results)
    assert peak == [1, 1, 1, 1]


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


def _receiving_client():
    voice_client = VoiceRecvClient.__new__(VoiceRecvClient)
    voice_client._player = MagicMock()
    voice_client._reader = MagicMock()
    return voice_client


async def _mix_tts(music_service):
    music_service.music_bot.main_loop = None
    with patch("features.tts.tts_handler.MixedAudioSource"), patch("asyncio.sleep", AsyncMock()):
        await _play_tts_with_mixing(
            1, music_service.music_bot.voice_clients[1], {"url": "https://example.com"}, "tts.wav",
            None, music_service.music_bot, MagicMock(), MagicMock(), 0.2, MagicMock(),
        )


@pytest.mark.parametrize("action", [
    lambda service: service.stop_music(1),
    lambda service: service.skip_music(1),
    _mix_tts,
])
async def test_stopping_music_keeps_voice_receive(action):
    voice_client = _receiving_client()
    player = voice_client._player
    service = MusicService(MagicMock(), MagicMock(voice_clients={1: voice_client}, queues={}))
    with patch.object(VoiceRecvClient, "play"):
        await action(service)
    player.stop.assert_called_once()
    voice_client._reader.stop.assert_not_called()


def test_stop_playback_supports_plain_voice_client():
    voice_client = discord.VoiceClient.__new__(discord.VoiceClient)
    player = voice_client._player = MagicMock()
    stop_playback(voice_client)
    player.stop.assert_called_once()
