import importlib.util
import io
import logging
import subprocess
import wave
from collections import deque
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import requests

from chatbot.gemini_integration import GeminiChatbot
from chatbot.xai_integration import UnavailableChatbot, XAIChatbot
from chatbot.zhipu_integration import ZhipuChatbot
from features.tts.piper_tts import PiperTTS
from features.tts.tts_handler import speak_tts_unified
from features.tts.xai_tts import XAITTSClient
from features.voice.voice_commands import VoiceCommandSink
from features.voice_perf import (
    SIDECAR_MODEL_HEADER,
    UTTERANCE_ID_HEADER,
    WAV_HEADER_LIMIT,
    VoiceStage,
    current_utterance_id,
    short_error,
    utterance_headers,
    utterance_scope,
    voice_stage,
    wav_duration_ms,
)
from flask_routes import create_flask_app
from tests.unit.test_whisper_server import _load_whisper_server
from tests.unit.test_xai_provider import FakeHTTP, _text_reply, _tool_reply

pytestmark = pytest.mark.unit

DEPLOY_DIR = Path(__file__).resolve().parents[2] / "deploy"
FIELDS = {
    "utterance_id", "stage", "provider", "model", "audio_in_ms", "latency_ms",
    "text_len", "fallback", "fallback_reason", "error", "ok",
}
FAKE_KEY = "xai-fake-perf-secret-123"
TRANSCRIPT = "qual a capital do brasil"
REPLY = "A capital fica em Brasilia."


def _wav(duration_ms=500, rate=16000):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(rate)
        wav_file.writeframes(b"\x00\x00" * (rate * duration_ms // 1000))
    return buffer.getvalue()


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in ("MODEL_PROVIDER", "WHISPER_PROVIDER", "TTS_PROVIDER", "XAI_API_KEY", "XAI_BASE_URL",
                 "XAI_MODEL", "XAI_STT_MODEL", "XAI_TTS_VOICE", "OPENAI_API_KEY", "WHISPER_MODEL", "WHISPER_SIDECAR_PROVIDER",
                 "PIPER_API_URL", "PIPER_MODEL_PATH", "ESPEAK_DATA"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def http():
    fake = FakeHTTP()
    with patch("requests.adapters.HTTPAdapter.send", side_effect=fake.send):
        yield fake


class PerfLog:
    def __init__(self, caplog):
        self.caplog = caplog

    @property
    def lines(self):
        return [r.getMessage() for r in self.caplog.records if r.getMessage().startswith("[voice-perf] ")]

    @property
    def records(self):
        return [dict(pair.split("=", 1) for pair in line.split()[1:]) for line in self.lines]

    def stage(self, name):
        return [record for record in self.records if record["stage"] == name]


@pytest.fixture
def perf(caplog):
    caplog.set_level(logging.INFO, logger="voice_perf")
    return PerfLog(caplog)


@pytest.fixture
def whisper_server():
    module = _load_whisper_server({})
    model = MagicMock()
    model.transcribe.return_value = {"text": TRANSCRIPT}
    module._local_model = model
    return module


@pytest.fixture
def piper_server(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(DEPLOY_DIR))
    spec = importlib.util.spec_from_file_location("piper_server_under_test", DEPLOY_DIR / "piper" / "server.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = tmp_path / "pt_BR-faber-medium.onnx"
    model.write_bytes(b"model")
    module.PIPER_MODEL_PATH = str(model)

    def run(cmd, **kwargs):
        Path(cmd[cmd.index("--output_file") + 1]).write_bytes(_wav(800))
        return MagicMock(returncode=0, stderr="")

    module.subprocess = MagicMock(run=MagicMock(side_effect=run), TimeoutExpired=subprocess.TimeoutExpired)
    return module


def _music_bot():
    music_bot = MagicMock(main_loop=None)
    music_bot.join_voice_channel = AsyncMock(return_value=MagicMock())
    music_bot.get_current_music_source.return_value = None
    return music_bot


def _speak(provider, providers, music_bot=None, generate=None, key=None, resolve=None):
    resolve = resolve or AsyncMock(return_value=(2, None))
    return _call_speak(providers, music_bot or _music_bot(), generate, key, resolve, 1, 2, REPLY, provider)


def _call_speak(providers, music_bot, generate, key, resolve, guild_id, channel_id, text, provider):
    return speak_tts_unified(
        guild_id, channel_id, text, provider, providers, generate, None, key, "voice", "eleven_model", "mp3",
        music_bot, resolve, None, None,
    )


def _sink(provider="xai", chatbot=None, providers=None, zhipu_key=None, openai_key=None):
    service = MagicMock()
    service.set_volume = AsyncMock()
    voice_client = MagicMock()
    voice_client.channel.id = 2
    service.music_bot.voice_clients = {1: voice_client}
    sink = VoiceCommandSink(
        MagicMock(), voice_client, 1, zhipu_key, provider, service, chatbot, providers,
        partial(_call_speak, providers or {}, _music_bot(), None, None, AsyncMock(return_value=(2, None))),
        openai_key,
    )
    sink._get_current_volume = AsyncMock(return_value=50.0)
    sink._get_text_channel = MagicMock(return_value=MagicMock(send=AsyncMock()))
    return sink


def _member():
    return MagicMock(id=7, display_name="Tester")


async def _say(sink, member):
    sink.audio_buffers[member.id] = deque([b"\xff\x7f" * 1920] * 25, maxlen=150)
    await sink.process_speech(member)


def _aiohttp_session(status=200, body=None, handler=None):
    response = MagicMock(status=status)
    response.json = AsyncMock(return_value=body or {})
    response.text = AsyncMock(return_value="failure")

    def post(url, **kwargs):
        if handler:
            handler(response, kwargs)
        context = MagicMock()
        context.__aenter__ = AsyncMock(return_value=response)
        context.__aexit__ = AsyncMock(return_value=None)
        return context

    session = MagicMock()
    session.__aenter__.return_value.post = MagicMock(side_effect=post)
    return session


class TestFormat:
    def test_all_fields_present(self, perf):
        with utterance_scope("abc123"):
            with voice_stage("stt", "xai", "model-a", audio_in_ms=1200) as stage:
                stage.set_text("hello")
        (record,) = perf.records
        assert set(record) == FIELDS
        assert record["utterance_id"] == "abc123"
        assert (record["stage"], record["provider"], record["model"]) == ("stt", "xai", "model-a")
        assert (record["audio_in_ms"], record["text_len"]) == ("1200", "5")
        assert record["latency_ms"].isdigit()
        assert (record["fallback"], record["fallback_reason"], record["error"], record["ok"]) == (
            "false", "none", "none", "true",
        )

    def test_exception_is_logged_and_reraised(self, perf):
        with pytest.raises(ValueError):
            with voice_stage("llm", "xai"):
                raise ValueError("boom")
        assert perf.records[0]["error"] == "ValueError"
        assert perf.records[0]["ok"] == "false"
        assert current_utterance_id() is None
        assert utterance_headers() == {}

    def test_unsafe_values_are_sanitized(self, perf):
        with utterance_scope("bad id\nstage=x") as utterance_id:
            VoiceStage("stt", "a b=c").finish()
        assert perf.records[0]["utterance_id"] == utterance_id != "bad id\nstage=x"
        assert perf.records[0]["provider"] == "a_b_c"

    @pytest.mark.parametrize("error,expected", [
        (RuntimeError("xAI /stt error: HTTP 503 - down"), "http_503"),
        (RuntimeError("xAI /stt request failed: ReadTimeout"), "timeout"),
        (requests.exceptions.ConnectionError("x"), "connection_error"),
        (type("ApiError", (Exception,), {"status_code": 429})("x"), "http_429"),
        (RuntimeError("Not connected to voice."), "RuntimeError"),
        (KeyError("x"), "KeyError"),
    ])
    def test_short_error(self, error, expected):
        assert short_error(error) == expected

    def test_wav_duration(self, tmp_path):
        path = tmp_path / "a.wav"
        path.write_bytes(_wav(750))
        stream = io.BytesIO(_wav(750))
        assert wav_duration_ms(str(path)) == 750
        assert wav_duration_ms(stream) == 750
        assert stream.tell() == 0
        assert wav_duration_ms(b"nope") is None

    def test_wav_duration_reads_only_header(self):
        audio = bytearray(_wav(5000))
        audio[40:44] = b"\xff\xff\xff\xff"
        stream = MagicMock(wraps=io.BytesIO(bytes(audio)))
        assert wav_duration_ms(stream) == 5000
        stream.read.assert_called_once_with(WAV_HEADER_LIMIT)
        assert stream.tell() == 0


class TestPropagation:
    async def test_same_id_across_all_stages_with_xai(self, perf, http, monkeypatch):
        monkeypatch.setenv("XAI_API_KEY", FAKE_KEY)
        http.reply({"text": "tangerina"})
        http.reply({"text": TRANSCRIPT})
        http.reply(_text_reply(REPLY))
        http.reply(content=_wav(900))
        sink = _sink(chatbot=XAIChatbot(FAKE_KEY), providers={"xai": XAITTSClient(FAKE_KEY)})
        member = _member()
        with patch("features.tts.tts_handler.discord.FFmpegPCMAudio"):
            await _say(sink, member)
            await _say(sink, member)
        assert [r["stage"] for r in perf.records] == ["stt", "wake", "stt", "wake", "llm", "tts", "playback"]
        assert len({r["utterance_id"] for r in perf.records}) == 1
        assert all(FIELDS <= set(r) and r["ok"] == "true" for r in perf.records)
        stt, llm, tts, playback = perf.records[2], *perf.records[4:]
        assert (stt["provider"], stt["model"], stt["audio_in_ms"]) == ("xai", "grok-voice-transcribe-2.0", "500")
        assert stt["text_len"] == str(len(TRANSCRIPT))
        assert (llm["provider"], llm["model"], llm["text_len"]) == ("xai", "grok-4.3", str(len(REPLY)))
        assert (tts["provider"], tts["model"], tts["audio_out_ms"]) == ("xai", "eve", "900")
        assert playback["audio_in_ms"] == "900"
        assert all(UTTERANCE_ID_HEADER not in request.headers for request in http.requests)

    async def test_separate_utterances_get_distinct_ids(self, perf):
        sink = _sink("sidecar")
        sink._transcribe_sidecar = AsyncMock(return_value="bom dia pessoal")
        await _say(sink, _member())
        await _say(sink, _member())
        first, second = perf.stage("stt")
        assert first["utterance_id"] != second["utterance_id"]

    async def test_id_reaches_both_sidecars(self, perf, monkeypatch, whisper_server, piper_server):
        monkeypatch.setenv("PIPER_API_URL", "http://piper:5001")

        def forward_stt(response, kwargs):
            result = whisper_server.app.test_client().post(
                "/transcribe", data={"file": (io.BytesIO(_wav()), "a.wav")}, headers=kwargs["headers"],
            )
            response.json = AsyncMock(return_value=result.get_json())

        def forward_tts(url, json, headers, **kwargs):
            result = piper_server.app.test_client().post("/tts", json=json, headers=headers)
            return MagicMock(status_code=result.status_code, iter_content=MagicMock(return_value=[result.data]))

        chatbot = XAIChatbot(FAKE_KEY)
        chatbot.generate_response = AsyncMock(return_value=REPLY)
        sink = _sink("sidecar", chatbot=chatbot, providers={"piper": PiperTTS()})
        member = _member()
        with utterance_scope("shared-id"):
            await sink._activate_listening_mode(member)
        with patch("aiohttp.ClientSession", return_value=_aiohttp_session(handler=forward_stt)), \
                patch("features.tts.http_tts.requests.post", side_effect=forward_tts), \
                patch("features.tts.tts_handler.discord.FFmpegPCMAudio"):
            await _say(sink, member)
        assert {r["utterance_id"] for r in perf.records} == {"shared-id"}
        sidecars = {r["component"]: r for r in perf.records if "component" in r}
        assert sidecars["whisper-sidecar"]["audio_in_ms"] == "500"
        assert sidecars["piper-sidecar"]["audio_out_ms"] == "800"
        assert sidecars["piper-sidecar"]["model"] == "pt_BR-faber-medium"
        assert set(sidecars["piper-sidecar"]) == FIELDS | {"component", "audio_out_ms"}


class TestFallback:
    @pytest.fixture(autouse=True)
    def _xai_without_key(self, monkeypatch):
        for name in ("MODEL_PROVIDER", "WHISPER_PROVIDER", "TTS_PROVIDER"):
            monkeypatch.setenv(name, "grok")

    async def test_missing_key_on_every_stage(self, perf, tmp_path):
        path = tmp_path / "a.wav"
        path.write_bytes(_wav())
        piper = MagicMock()
        piper.generate_speech.return_value = str(path)
        sink = _sink("sidecar", chatbot=UnavailableChatbot(), providers={"piper": piper})
        sink._transcribe_sidecar = AsyncMock(return_value=TRANSCRIPT)
        member = _member()
        sink.listening_mode[member.id] = True
        with patch("features.tts.tts_handler.discord.FFmpegPCMAudio"):
            await _say(sink, member)
        for name in ("stt", "llm", "tts"):
            (record,) = perf.stage(name)
            assert (record["fallback"], record["fallback_reason"]) == ("true", "missing_key")
        assert perf.stage("llm")[0]["error"] == "missing_key"
        assert perf.stage("playback")[0]["fallback"] == "false"

    async def test_unconfigured_stages(self, perf):
        sink = _sink("sidecar")
        member = _member()
        await sink._handle_listening_mode(member, TRANSCRIPT)
        await sink._speak_response_if_enabled(REPLY)
        await _speak("piper", {})
        assert [(r["stage"], r["error"]) for r in perf.records] == [
            ("llm", "not_configured"), ("tts", "not_configured"), ("tts", "not_configured"),
        ]
        assert all(r["fallback_reason"] == "missing_key" for r in perf.records)

    async def test_model_fallback_is_combined(self, perf):
        with patch("chatbot.zhipu_integration.ZhipuAI"):
            chatbot = ZhipuChatbot("zhipu-key")
        completion = MagicMock()
        completion.choices = [MagicMock(message=MagicMock(content=REPLY))]
        chatbot._make_sync_api_request = MagicMock(side_effect=[RuntimeError("down"), completion])
        await _sink(chatbot=chatbot)._handle_listening_mode(_member(), TRANSCRIPT)
        (record,) = perf.stage("llm")
        assert (record["provider"], record["model"]) == ("zhipu", "glm-4-flash")
        assert record["fallback_reason"] == "missing_key,model_error"

    @pytest.mark.parametrize("chatbot_class,client", [
        (ZhipuChatbot, "chatbot.zhipu_integration.ZhipuAI"),
        (GeminiChatbot, "chatbot.gemini_integration.genai.Client"),
    ])
    async def test_model_follows_last_call_in_tool_loop(self, perf, chatbot_class, client):
        with patch(client):
            chatbot = chatbot_class("llm-key")
        primary, fallback = chatbot._get_models_to_try()[:2]
        tool_turn = SimpleNamespace(choices=[SimpleNamespace(calls=["call"], content="", finish_reason="tool_calls")])
        final_turn = SimpleNamespace(choices=[SimpleNamespace(calls=[], content=REPLY, finish_reason="stop")])
        chatbot._extract_tool_calls = lambda choice: choice.calls
        chatbot._extract_choice_content = lambda choice: choice.content
        chatbot._parse_tool_call = lambda call: ("MusicStop", {"guild_id": 1})
        chatbot._make_sync_api_request = MagicMock(side_effect=[RuntimeError("down"), tool_turn, final_turn])
        with _sink(chatbot=chatbot)._llm_stage():
            await chatbot.generate_response_with_tools(
                "para", guild_id=1, app_functions={"stop_music": AsyncMock(return_value={"success": True})},
            )
        assert [c.args[0] for c in chatbot._make_sync_api_request.call_args_list] == [primary, fallback, primary]
        (record,) = perf.stage("llm")
        assert record["model"] == primary
        assert record["fallback_reason"] == "missing_key,model_error"

    async def test_unknown_stt_provider(self, perf):
        sink = _sink("mystery", zhipu_key="zhipu-key")
        with patch("aiohttp.ClientSession", return_value=_aiohttp_session(body={"text": TRANSCRIPT})):
            await sink._transcribe_audio(io.BytesIO(_wav()))
        (record,) = perf.records
        assert (record["provider"], record["model"]) == ("zhipu", "glm-asr-2512")
        assert (record["fallback"], record["fallback_reason"]) == ("true", "unknown_provider")


class TestProviders:
    @pytest.mark.parametrize("provider,model,error", [
        ("openai-api", "whisper-1", "missing_key"),
        ("zhipu", "glm-asr-2512", "missing_key"),
        ("openai", "medium", "missing_dependency"),
    ])
    async def test_stt_setup_errors(self, perf, provider, model, error):
        with patch("features.voice.voice_commands.whisper", None):
            await _sink(provider)._transcribe_audio(io.BytesIO(_wav()))
        (record,) = perf.records
        assert (record["provider"], record["model"], record["error"], record["ok"]) == (provider, model, error, "false")

    @pytest.mark.parametrize("provider", ["sidecar", "zhipu"])
    async def test_stt_http_errors(self, perf, monkeypatch, provider):
        monkeypatch.setenv("WHISPER_SIDECAR_PROVIDER", "openai-api")
        sink = _sink(provider, zhipu_key="zhipu-key")
        with patch("aiohttp.ClientSession", return_value=_aiohttp_session(status=502)):
            await sink._transcribe_audio(io.BytesIO(_wav()))
        assert perf.records[0]["error"] == "http_502"
        assert perf.records[0]["model"] == ("whisper-1" if provider == "sidecar" else "glm-asr-2512")

    async def test_llm_without_completion(self, perf, http):
        chatbot = XAIChatbot(FAKE_KEY)
        http.reply({"status": "completed", "output": []})
        http.reply(_tool_reply("call-1", "MusicStop", '{"guild_id": 1}'))
        http.reply({"status": "completed", "output": []})
        with voice_stage("llm", "xai"):
            await chatbot.generate_response_with_tools("oi")
        with voice_stage("llm", "xai"):
            await chatbot.generate_response_with_tools(
                "para", guild_id=1, app_functions={"stop_music": AsyncMock(return_value={"success": True})},
            )
        assert [r["error"] for r in perf.records] == ["no_completion", "none"]

    async def test_elevenlabs(self, perf):
        with patch("features.tts.tts_handler.discord.FFmpegPCMAudio"), \
                patch("features.tts.tts_handler.discord.PCMVolumeTransformer"):
            await _speak("elevenlabs", {}, generate=MagicMock(return_value=b"m" * 16000), key="eleven-key")
        await _speak("elevenlabs", {})
        tts, playback, missing = perf.records
        assert (tts["provider"], tts["model"], tts["ok"]) == ("elevenlabs", "eleven_model", "true")
        assert tts["audio_out_ms"] == playback["audio_in_ms"] == "1000"
        assert playback["utterance_id"] == tts["utterance_id"]
        assert missing["error"] == "missing_key"

    async def test_playback_failures(self, perf, tmp_path):
        path = tmp_path / "a.wav"
        client = MagicMock()
        client.generate_speech.side_effect = lambda text: str(path.write_bytes(_wav()) and path)
        providers = {"omnivoice": client}
        await _speak("omnivoice", providers, resolve=AsyncMock(return_value=(None, "no channel")))
        with pytest.raises(RuntimeError):
            await _speak("omnivoice", providers, resolve=AsyncMock(side_effect=RuntimeError()))
        music_bot = _music_bot()
        music_bot.join_voice_channel = AsyncMock(return_value=None)
        await _speak("omnivoice", providers, music_bot=music_bot)
        music_bot.join_voice_channel = AsyncMock(side_effect=RuntimeError())
        with pytest.raises(RuntimeError):
            await _speak("omnivoice", providers, music_bot=music_bot)
        with patch("features.tts.tts_handler.discord.FFmpegPCMAudio", side_effect=OSError()):
            await _speak("omnivoice", providers)
        assert perf.stage("tts")[0]["model"] == "k2-fsa/OmniVoice"
        assert [r["error"] for r in perf.stage("playback")] == [
            "channel_unavailable", "RuntimeError", "join_failed", "RuntimeError", "OSError",
        ]


    @pytest.mark.parametrize("clients", [{}, {1: MagicMock(is_connected=MagicMock(return_value=False))}])
    async def test_disconnected_voice_client(self, perf, clients):
        chatbot = XAIChatbot(FAKE_KEY)
        chatbot.generate_response = AsyncMock(return_value=REPLY)
        sink = _sink(chatbot=chatbot, providers={"xai": MagicMock()})
        sink.speak_tts_func = AsyncMock()
        sink.music_service.music_bot.voice_clients = clients
        with utterance_scope("gone"):
            await sink._handle_listening_mode(_member(), TRANSCRIPT)
        sink.speak_tts_func.assert_not_awaited()
        llm, playback = perf.records
        assert llm["stage"] == "llm"
        assert (playback["stage"], playback["provider"], playback["utterance_id"]) == ("playback", "discord", "gone")
        assert (playback["error"], playback["ok"], playback["text_len"]) == ("voice_disconnected", "false", str(len(REPLY)))


class TestRedaction:
    async def test_no_key_or_text_in_output(self, perf, http, monkeypatch):
        monkeypatch.setenv("XAI_API_KEY", FAKE_KEY)
        leak = f"Authorization: Bearer {FAKE_KEY} {TRANSCRIPT} {REPLY}"
        http.reply({"error": leak}, status=401)
        http.reply({"error": leak}, status=500)
        http.reply({"error": leak}, status=403)
        sink = _sink(chatbot=XAIChatbot(FAKE_KEY), providers={"xai": XAITTSClient(FAKE_KEY)})
        with patch("aiohttp.ClientSession", return_value=_aiohttp_session(status=401)):
            await sink._transcribe_audio(io.BytesIO(_wav()))
        await sink._handle_listening_mode(_member(), TRANSCRIPT)
        assert [r["error"] for r in perf.records] == ["http_401", "http_500", "http_403"]
        assert perf.records[0]["fallback_reason"] == "auth_error"
        output = "\n".join(perf.lines)
        for secret in (FAKE_KEY, "Bearer", "Authorization", TRANSCRIPT, REPLY):
            assert secret not in output

    async def test_openai_error_message_is_not_logged(self, perf):
        sink = _sink("openai-api", openai_key="opaque-openai-secret")
        with patch("features.voice.voice_commands.transcribe_openai_whisper",
                   side_effect=RuntimeError("bad key opaque-openai-secret")):
            await sink._transcribe_audio(io.BytesIO(_wav()))
        assert "opaque-openai-secret" not in perf.lines[0]

    @pytest.mark.parametrize("value", ["opaque-env-secret", f"Bearer {FAKE_KEY}", "sk-abcdefghijkl"])
    def test_secret_in_field_is_redacted(self, perf, monkeypatch, value):
        monkeypatch.setenv("ZHIPU_API_KEY", "opaque-env-secret")
        VoiceStage("llm", "zhipu", value).finish()
        assert perf.records[0]["model"] == "redacted"


class TestSidecarsAndRoutes:
    def _transcribe(self, server, headers=None):
        return server.app.test_client().post(
            "/transcribe", data={"file": (io.BytesIO(_wav()), "a.wav")}, headers=headers or {},
        )

    def test_whisper_sidecar(self, perf, whisper_server):
        self._transcribe(whisper_server, {UTTERANCE_ID_HEADER: "u1"})
        whisper_server._local_model.transcribe.side_effect = RuntimeError("secret detail")
        self._transcribe(whisper_server)
        ok, failed = perf.records
        assert (ok["utterance_id"], ok["stage"], ok["component"]) == ("u1", "stt", "whisper-sidecar")
        assert (ok["provider"], ok["model"], ok["fallback_reason"]) == ("local", "base", "none")
        assert ok["text_len"] == str(len(TRANSCRIPT))
        assert (failed["error"], failed["ok"]) == ("RuntimeError", "false")
        assert failed["utterance_id"] != "none"

    def test_whisper_sidecar_openai(self, perf):
        server = _load_whisper_server({"OPENAI_API_KEY": "sk-sidecar-secret", "WHISPER_SIDECAR_PROVIDER": "openai-api"})
        with patch.object(server, "transcribe_openai_whisper", return_value=TRANSCRIPT):
            self._transcribe(server)
        assert (perf.records[0]["provider"], perf.records[0]["model"]) == ("openai-api", "whisper-1")
        assert "sk-sidecar-secret" not in perf.lines[0]

    def test_whisper_sidecar_ignores_openai_key(self, perf):
        server = _load_whisper_server({"OPENAI_API_KEY": "sk-sidecar-secret"})
        server._local_model = MagicMock()
        server._local_model.transcribe.return_value = {"text": TRANSCRIPT}
        self._transcribe(server)
        assert (perf.records[0]["provider"], perf.records[0]["fallback"]) == ("local", "false")

    def test_piper_sidecar_errors(self, perf, piper_server):
        client = piper_server.app.test_client()
        piper_server.subprocess.run.side_effect = [
            MagicMock(returncode=2, stderr=REPLY), subprocess.TimeoutExpired("piper", 30), OSError(REPLY),
        ]
        for _ in range(3):
            client.post("/tts", json={"text": REPLY})
        piper_server.PIPER_MODEL_PATH = "/missing/model.onnx"
        client.post("/tts", json={"text": REPLY})
        assert [r["error"] for r in perf.records] == ["exit_2", "timeout", "OSError", "model_not_found"]
        assert all(r["ok"] == "false" for r in perf.records)
        assert REPLY not in "\n".join(perf.lines)

    def test_flask_routes(self, perf, tmp_path):
        path = tmp_path / "a.wav"
        path.write_bytes(_wav())
        piper = MagicMock()
        piper.generate_speech.return_value = str(path)
        app, _ = create_flask_app(MagicMock(), MagicMock(), MagicMock(), None, AsyncMock(), tts_providers={"piper": piper})
        client = app.test_client()
        client.post("/tts/preview", json={"text": REPLY})
        ok = MagicMock(status_code=200)
        ok.json.return_value = {"text": TRANSCRIPT}
        invalid = MagicMock(status_code=200)
        invalid.json.side_effect = ValueError()
        outcomes = [ok, MagicMock(status_code=500), invalid, requests.exceptions.Timeout(),
                    requests.exceptions.ConnectionError()]
        with patch("flask_routes.requests.post", side_effect=outcomes) as post:
            for _ in outcomes:
                client.post("/stt/transcribe", data={"file": (io.BytesIO(_wav()), "a.wav")})
        assert perf.stage("tts")[0]["audio_out_ms"] == "500"
        stt = perf.stage("stt")
        assert [r["error"] for r in stt] == ["none", "http_500", "invalid_json", "timeout", "connection_error"]
        assert stt[0]["audio_in_ms"] == "500"
        assert post.call_args_list[0].kwargs["headers"] == {UTTERANCE_ID_HEADER: stt[0]["utterance_id"]}

    @pytest.mark.parametrize("status", [200, 500])
    async def test_bot_reports_model_run_by_sidecars(self, perf, monkeypatch, tmp_path, whisper_server, piper_server, status):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        monkeypatch.setenv("PIPER_API_URL", "http://piper:5001")
        whisper_server.WHISPER_MODEL_NAME = "small"
        model = tmp_path / "pt_BR-edresson-low.onnx"
        model.write_bytes(b"model")
        piper_server.PIPER_MODEL_PATH = str(model)
        if status == 500:
            whisper_server._local_model.transcribe.side_effect = RuntimeError("down")
            piper_server.subprocess.run.side_effect = RuntimeError("down")

        def forward_stt(response, kwargs):
            result = self._transcribe(whisper_server, kwargs["headers"])
            response.status = result.status_code
            response.headers = result.headers
            response.json = AsyncMock(return_value=result.get_json())

        def forward_http(url, headers, **kwargs):
            if url.endswith("/tts"):
                result = piper_server.app.test_client().post("/tts", json=kwargs["json"], headers=headers)
            else:
                result = self._transcribe(whisper_server, headers)
            return MagicMock(
                status_code=result.status_code, headers=result.headers,
                json=MagicMock(return_value=result.get_json()),
                iter_content=MagicMock(return_value=[result.data]),
            )

        with patch("aiohttp.ClientSession", return_value=_aiohttp_session(handler=forward_stt)):
            await _sink("sidecar")._transcribe_audio(io.BytesIO(_wav()))
        piper = PiperTTS()
        app, _ = create_flask_app(MagicMock(), MagicMock(), MagicMock(), None, AsyncMock(), tts_providers={"piper": piper})
        client = app.test_client()
        with patch("requests.post", side_effect=forward_http), patch("features.tts.tts_handler.discord.FFmpegPCMAudio"):
            client.post("/stt/transcribe", data={"file": (io.BytesIO(_wav()), "a.wav")})
            client.post("/tts/preview", json={"text": REPLY})
            with pytest.raises(RuntimeError) if status == 500 else nullcontext():
                await _speak("piper", {"piper": piper})
        bot_records = [r for r in perf.records if "component" not in r and r["stage"] in ("stt", "tts")]
        assert [(r["stage"], r["model"]) for r in bot_records] == [("stt", "small")] * 2 + [("tts", "pt_BR-edresson-low")] * 2
        assert {r["ok"] for r in bot_records} == {"true" if status == 200 else "false"}

    def test_sidecar_model_header_is_sanitized(self, whisper_server):
        whisper_server.WHISPER_MODEL_NAME = "bad\nmodel"
        assert self._transcribe(whisper_server).headers[SIDECAR_MODEL_HEADER] == "bad_model"
