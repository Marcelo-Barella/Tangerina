import importlib
import io
import json
import logging
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import requests

from chatbot.xai_config import is_xai_provider, xai_api_key_from_env
from chatbot.xai_integration import UNAVAILABLE_REPLY, UnavailableChatbot, XAIChatbot
from features.tts.http_tts import cleanup_tts_file
from features.tts.tts_handler import speak_tts_unified
from features.tts.xai_tts import XAITTSClient
from features.voice.voice_commands import VoiceCommandSink
from features.voice.xai_stt import transcribe_xai
from tests.unit.test_app_startup import _cleanup_app_import_stubs, _reload_app

pytestmark = pytest.mark.unit

FAKE_KEY = "xai-fake-test-key"
ERROR_REPLY = "Deu ruim aqui do meu lado. Tenta de novo em instantes."
MISSING_KEYS = [None, "", "   ", "your_xai_api_key_here", "<YOUR_XAI_API_KEY_HERE>", "changeme"]


@pytest.fixture(autouse=True)
def _clean_xai_env(monkeypatch):
    for name in ("XAI_BASE_URL", "XAI_MODEL", "XAI_STT_MODEL", "XAI_TTS_VOICE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("XAI_API_KEY", FAKE_KEY)


class FakeHTTP:
    def __init__(self):
        self.requests = []
        self.replies = []

    def reply(self, body=None, status=200, content=None):
        self.replies.append((status, content if content is not None else json.dumps(body).encode()))

    def send(self, request, **kwargs):
        self.requests.append(request)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        response = requests.Response()
        response.status_code, response._content = reply
        response.request = request
        response.url = request.url
        return response

    def json_body(self, index=0):
        return json.loads(self.requests[index].body)


@pytest.fixture
def http():
    fake = FakeHTTP()
    with patch("requests.adapters.HTTPAdapter.send", side_effect=fake.send):
        yield fake


def _text_reply(text, status="completed"):
    return {
        "status": status,
        "output": [
            {"type": "reasoning", "summary": []},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]},
        ],
    }


def _tool_reply(call_id, name, arguments):
    return {
        "status": "completed",
        "output": [
            {"type": "function_call", "id": f"fc_{call_id}", "call_id": call_id, "name": name, "arguments": arguments}
        ],
    }


def _boot(**env):
    for module in ("chatbot.gemini_integration", "chatbot.memory_manager", "chatbot.zhipu_integration",
                   "chatbot.web_search_service", "features.music.spotify_integration", "elevenlabs"):
        importlib.import_module(module)
    return _reload_app({"DISCORD_BOT_TOKEN": "test-token", "OMNIVOICE_API_URL": "http://omni:5003", **env})


def _xai_warnings(caplog):
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING and "XAI_API_KEY" in r.getMessage()]


def _sink(provider="xai", tts_providers=None):
    return VoiceCommandSink(
        MagicMock(), MagicMock(), 1, None, provider, MagicMock(),
        tts_providers=tts_providers, speak_tts_func=AsyncMock(return_value={"success": True}),
    )


class TestConfig:
    @pytest.mark.parametrize("value", ["xai", "grok", " XAI ", "Grok"])
    def test_accepts_aliases(self, value):
        assert is_xai_provider(value)

    @pytest.mark.parametrize("value", [None, "", "openai", "sidecar"])
    def test_rejects_other_providers(self, value):
        assert not is_xai_provider(value)

    @pytest.mark.parametrize("value", MISSING_KEYS)
    def test_missing_key(self, monkeypatch, value):
        monkeypatch.delenv("XAI_API_KEY")
        if value is not None:
            monkeypatch.setenv("XAI_API_KEY", value)
        assert xai_api_key_from_env() is None


class TestStartup:
    @pytest.mark.parametrize("alias", ["xai", "grok"])
    def test_selects_xai_for_every_stage(self, caplog, alias):
        app = _boot(MODEL_PROVIDER=alias, WHISPER_PROVIDER=alias, TTS_PROVIDER=alias, XAI_API_KEY=FAKE_KEY)
        assert isinstance(app.chatbot, XAIChatbot)
        assert app.MODEL_PROVIDER == "xai"
        assert app.music_bot.whisper_provider == "xai"
        assert app.TTS_PROVIDER == "xai"
        assert isinstance(app.tts_providers["xai"], XAITTSClient)
        assert not _xai_warnings(caplog)
        assert FAKE_KEY not in caplog.text

    def test_key_alone_keeps_defaults(self):
        app = _boot(XAI_API_KEY=FAKE_KEY)
        assert app.MODEL_PROVIDER == "zhipu"
        assert app.music_bot.whisper_provider == "sidecar"
        assert app.TTS_PROVIDER == "elevenlabs"
        assert "xai" not in app.tts_providers

    @pytest.mark.parametrize("key", MISSING_KEYS)
    async def test_missing_key_falls_back_with_one_warning_per_stage(self, caplog, key):
        env = {"MODEL_PROVIDER": "grok", "WHISPER_PROVIDER": "xai", "TTS_PROVIDER": "xai"}
        if key is not None:
            env["XAI_API_KEY"] = key
        env["ZHIPU_API_KEY"] = "your_zhipu_api_key_here"
        piper = MagicMock()
        with patch("features.tts.piper_tts.PiperTTS", return_value=piper):
            app = _boot(**env)
        assert app.music_bot.whisper_provider == "sidecar"
        assert app.TTS_PROVIDER == "piper"
        assert app.tts_providers["piper"] is piper
        assert isinstance(app.chatbot, UnavailableChatbot)
        assert await app.chatbot.generate_response("oi") == UNAVAILABLE_REPLY
        assert await app.chatbot.generate_response_with_tools("oi", [], 1, 2, 3, {}, {}) == (UNAVAILABLE_REPLY, [])
        warnings = _xai_warnings(caplog)
        assert len(warnings) == 3
        for name in ("MODEL_PROVIDER", "WHISPER_PROVIDER", "TTS_PROVIDER"):
            assert sum(name in w for w in warnings) == 1

    def test_stt_fallback_ignores_openai_key(self):
        app = _boot(WHISPER_PROVIDER="xai", OPENAI_API_KEY="sk-test")
        assert app.music_bot.whisper_provider == "sidecar"

    def test_chat_falls_back_to_keyed_provider(self, caplog):
        fallback = MagicMock()
        with patch("chatbot.openai_integration.OpenAIChatbot", return_value=fallback) as factory:
            app = _boot(MODEL_PROVIDER="xai", OPENAI_API_KEY="sk-test")
        assert app.chatbot is fallback
        assert app.MODEL_PROVIDER == "openai"
        factory.assert_called_once()
        assert len(_xai_warnings(caplog)) == 1

    def test_chat_fallback_init_failure_does_not_crash(self, caplog):
        with patch("chatbot.openai_integration.OpenAIChatbot", side_effect=RuntimeError("boom")):
            app = _boot(MODEL_PROVIDER="xai", OPENAI_API_KEY="sk-test")
        assert isinstance(app.chatbot, UnavailableChatbot)
        assert len(_xai_warnings(caplog)) == 1


class TestChat:
    async def test_request_shape(self, http):
        http.reply(_text_reply("Olá!"))
        assert await XAIChatbot(FAKE_KEY).generate_response("oi") == "Olá!"
        request = http.requests[0]
        assert request.method == "POST"
        assert request.url == "https://api.x.ai/v1/responses"
        assert request.headers["Authorization"] == f"Bearer {FAKE_KEY}"
        body = http.json_body()
        assert body["model"] == "grok-4.3"
        assert body["input"][0]["role"] == "system"
        assert body["input"][-1] == {"role": "user", "content": "oi"}
        assert body["max_output_tokens"] == 600
        assert body["store"] is False
        assert "tools" not in body

    async def test_env_overrides(self, http, monkeypatch):
        monkeypatch.setenv("XAI_BASE_URL", "https://example.test/v1/")
        monkeypatch.setenv("XAI_MODEL", "grok-4.7")
        http.reply(_text_reply("ok"))
        await XAIChatbot(FAKE_KEY).generate_response("oi")
        assert http.requests[0].url == "https://example.test/v1/responses"
        assert http.json_body()["model"] == "grok-4.7"

    async def test_tool_round_trip(self, http):
        http.reply(_tool_reply("call-1", "MusicStop", '{"guild_id": 1}'))
        http.reply(_text_reply("Parei a música."))
        stop = AsyncMock(return_value={"success": True})
        reply, calls = await XAIChatbot(FAKE_KEY).generate_response_with_tools(
            "para a música", guild_id=1, app_functions={"stop_music": stop}
        )
        assert reply == "Parei a música."
        assert calls[0]["tool"] == "MusicStop"
        stop.assert_awaited_once_with(1)
        tool = http.json_body(0)["tools"][0]
        assert set(tool) == {"type", "name", "description", "parameters"}
        assert http.json_body(1)["input"][-2:] == [
            {"type": "function_call", "call_id": "call-1", "name": "MusicStop", "arguments": '{"guild_id": 1}'},
            {"type": "function_call_output", "call_id": "call-1", "output": '{"success": true}'},
        ]

    async def test_tool_follow_up_keeps_reasoning(self, http):
        reasoning = {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "enc"}
        first = _tool_reply("call-1", "MusicStop", '{"guild_id": 1}')
        first["output"].insert(0, reasoning)
        http.reply(first)
        http.reply(_text_reply("Parei."))
        await XAIChatbot(FAKE_KEY).generate_response_with_tools(
            "para", guild_id=1, app_functions={"stop_music": AsyncMock(return_value={"success": True})}
        )
        follow_up = http.json_body(1)["input"]
        assert follow_up[-3] == reasoning
        assert follow_up[-2]["type"] == "function_call"
        assert all("_xai_reasoning" not in item for item in follow_up)

    async def test_truncated_reply_is_kept(self, http):
        http.reply(_text_reply("parcial", status="incomplete"))
        reply, _ = await XAIChatbot(FAKE_KEY).generate_response_with_tools("oi")
        assert reply == "parcial"

    @pytest.mark.parametrize(
        "failure",
        [(401, b'{"error": "bad key"}'), (429, b"slow down"), (200, b"not json"), (200, b"[]"),
         (200, b'{"error": {"message": "failed"}}'), requests.exceptions.Timeout()],
    )
    async def test_errors_are_handled(self, http, failure):
        http.replies.append(failure)
        assert await XAIChatbot(FAKE_KEY).generate_response("oi") == ERROR_REPLY

    async def test_error_does_not_leak_key(self, http, caplog):
        http.reply({"error": f"invalid {FAKE_KEY}"}, status=400)
        reply, _ = await XAIChatbot(FAKE_KEY).generate_response_with_tools("oi")
        assert reply == ERROR_REPLY
        assert "HTTP 400" in caplog.text
        assert FAKE_KEY not in caplog.text


class TestSTT:
    async def test_request_shape(self, http):
        http.reply({"text": " toca música "})
        assert await _sink()._transcribe_audio(io.BytesIO(b"RIFFdata"), "prompt") == "toca música"
        request = http.requests[0]
        assert request.url == "https://api.x.ai/v1/stt"
        assert request.headers["Authorization"] == f"Bearer {FAKE_KEY}"
        body = request.body
        assert b'name="model"\r\n\r\ngrok-voice-transcribe-2.0' in body
        assert b'name="language"\r\n\r\npt' in body
        assert b'name="format"\r\n\r\ntrue' in body
        assert body.rindex(b'; name="') + 2 == body.index(b'name="file"; filename="audio.wav"')
        assert b"RIFFdata" in body

    def test_model_override_without_language(self, http, monkeypatch):
        monkeypatch.setenv("XAI_STT_MODEL", "custom-stt")
        http.reply({"text": "ok"})
        assert transcribe_xai(b"RIFF") == "ok"
        body = http.requests[0].body
        assert b"custom-stt" in body
        assert b'name="format"' not in body

    async def test_empty_transcript(self, http):
        http.reply({"text": ""})
        assert await _sink()._transcribe_audio(io.BytesIO(b"RIFF")) is None

    @pytest.mark.parametrize("failure", [(503, b"down"), (200, b"nope"), requests.exceptions.ConnectionError()])
    async def test_errors_return_none(self, http, failure):
        http.replies.append(failure)
        sink = _sink()
        sink._transcribe_sidecar = AsyncMock(return_value=None)
        assert await sink._transcribe_audio(io.BytesIO(b"RIFF")) is None

    async def test_missing_key_sends_nothing(self, http, monkeypatch):
        monkeypatch.delenv("XAI_API_KEY")
        sink = _sink()
        sink._transcribe_sidecar = AsyncMock(return_value=None)
        assert await sink._transcribe_audio(io.BytesIO(b"RIFF")) is None
        assert not http.requests


class TestTTS:
    def test_request_shape(self, http, tmp_path):
        http.reply(content=b"RIFFwav")
        path = XAITTSClient(FAKE_KEY).generate_speech("oi", str(tmp_path / "a.wav"))
        assert (tmp_path / "a.wav").read_bytes() == b"RIFFwav"
        assert path == str(tmp_path / "a.wav")
        assert http.requests[0].url == "https://api.x.ai/v1/tts"
        assert http.requests[0].headers["Authorization"] == f"Bearer {FAKE_KEY}"
        assert http.json_body() == {
            "text": "oi", "voice_id": "eve", "language": "pt-BR", "output_format": {"codec": "wav"},
        }

    def test_voice_override(self, http, monkeypatch, tmp_path):
        monkeypatch.setenv("XAI_TTS_VOICE", "ara")
        http.reply(content=b"RIFF")
        XAITTSClient(FAKE_KEY).generate_speech("oi", str(tmp_path / "a.wav"))
        assert http.json_body()["voice_id"] == "ara"

    def test_blank_text(self):
        with pytest.raises(ValueError):
            XAITTSClient(FAKE_KEY).generate_speech(" ")

    @pytest.mark.parametrize("failure", [(404, b"unknown voice"), (200, b""), requests.exceptions.Timeout()])
    def test_errors_raise(self, http, failure):
        http.replies.append(failure)
        with pytest.raises(RuntimeError):
            XAITTSClient(FAKE_KEY).generate_speech("oi")

    async def test_handler_plays_xai_audio(self, http):
        http.reply(content=b"RIFF")
        music_bot = MagicMock(main_loop=None)
        music_bot.join_voice_channel = AsyncMock(return_value=MagicMock())
        music_bot.get_current_music_source.return_value = None
        client = XAITTSClient(FAKE_KEY)
        with patch("features.tts.tts_handler.discord.FFmpegPCMAudio") as player:
            result = await speak_tts_unified(
                1, 2, "oi", "xai", {"xai": client}, None, None, None, None, None, None,
                music_bot, AsyncMock(return_value=(2, None)), None, None,
            )
        cleanup_tts_file(player.call_args.args[0])
        assert result == {"success": True, "message": "Speaking with xAI..."}

    def test_preview_route_rejects_xai(self, http):
        from flask_routes import create_flask_app

        app, _ = create_flask_app(
            MagicMock(), MagicMock(), MagicMock(), None, AsyncMock(),
            tts_providers={"xai": XAITTSClient(FAKE_KEY)},
        )
        response = app.test_client().post("/tts/preview", json={"text": "oi", "provider": "xai"})
        assert response.status_code == 400
        assert not http.requests

    @pytest.mark.parametrize("provider", ["xai", "piper"])
    async def test_voice_path_uses_active_provider(self, provider):
        sink = _sink(tts_providers={provider: MagicMock()})
        sink.music_service.music_bot.voice_clients = {1: sink._voice_client}
        sink._voice_client.channel.id = 2
        sink._voice_client.is_playing.return_value = False
        await sink._speak_response_if_enabled("oi")
        sink.speak_tts_func.assert_awaited_once_with(1, 2, "oi", provider)
        await sink._play_join_ready_cue()
        assert sink.speak_tts_func.await_args.args[3] == provider
