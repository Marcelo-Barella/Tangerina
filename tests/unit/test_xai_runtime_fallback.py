import asyncio
import io
import json
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import discord
import pytest
import requests
from google.genai import types

from chatbot.gemini_integration import GeminiChatbot, normalize_gemini_response_to_openai_like
from chatbot.openai_integration import OpenAIChatbot
from chatbot.provider_errors import ProviderError, classify_error, classify_status
from chatbot.xai_config import post_xai
from chatbot.xai_integration import XAI_CHAT_TIMEOUT, XAIChatbot
from chatbot.zhipu_integration import ZhipuChatbot
from features.tts.xai_tts import XAI_TTS_TIMEOUT, XAITTSClient
from features.voice_perf import utterance_scope, voice_stage
from flask_routes import TTS_SPEAK_TIMEOUT, create_flask_app
from tests.fixtures.discord_fixtures import create_caller_bot
from tests.unit.test_app_startup import _cleanup_app_import_stubs
from tests.unit.test_voice_perf import PerfLog, _aiohttp_session, _member, _music_bot, _sink, _speak, _wav
from tests.unit.test_xai_provider import ERROR_REPLY, FakeHTTP, _boot, _text_reply, _tool_reply

pytestmark = pytest.mark.unit

FAKE_KEY = "xai-fake-fallback-key"
REPLY = "Resposta alternativa."


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in ("MODEL_PROVIDER", "WHISPER_PROVIDER", "TTS_PROVIDER", "XAI_BASE_URL", "XAI_MODEL",
                 "XAI_STT_MODEL", "XAI_TTS_VOICE", "OPENAI_API_KEY", "OPENAI_MODEL", "WHISPER_MODEL",
                 "PIPER_API_URL", "PIPER_MODEL_PATH"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("XAI_API_KEY", FAKE_KEY)


@pytest.fixture
def http():
    fake = FakeHTTP()
    with patch("requests.adapters.HTTPAdapter.send", side_effect=fake.send):
        yield fake


@pytest.fixture
def perf(caplog):
    caplog.set_level(logging.INFO, logger="voice_perf")
    return PerfLog(caplog)


def _completion(content=None, calls=()):
    tool_calls = [
        SimpleNamespace(id=f"fb-{index}", function=SimpleNamespace(name=name, arguments=json.dumps(params)))
        for index, (name, params) in enumerate(calls)
    ]
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(finish_reason="tool_calls" if calls else "stop", message=message)])


def _openai(*outcomes):
    provider = OpenAIChatbot("sk-fallback-test")
    provider.seen = []
    pending = list(outcomes)

    def respond(model, messages, max_tokens, tools):
        provider.seen.append({"messages": json.loads(json.dumps(messages)), "tools": tools, "max_tokens": max_tokens})
        outcome = pending.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    provider._make_sync_api_request = respond
    return provider


def _chatbot(*providers):
    chatbot = XAIChatbot(FAKE_KEY)
    chatbot.set_fallback_providers(providers or [("openai", _openai(_completion(REPLY)))])
    return chatbot


def _status_error(status):
    return type("StatusError", (Exception,), {"status_code": status})("failed")


def _outcome(record):
    return record["provider"], record["fallback"], record["fallback_reason"], record["error"], record["ok"]


def _tool_names(seen):
    return {tool["function"]["name"] for tool in seen["tools"]}


class TestClassification:
    @pytest.mark.parametrize("status,detail,reason", [
        (400, "Incorrect API key provided.", "auth_error"),
        (400, "bad field", "invalid_request"),
        (401, "", "auth_error"),
        (402, "", "quota_exceeded"),
        (403, "", "auth_error"),
        (403, "Your team has either used all available credits or reached its monthly spending limit.", "quota_exceeded"),
        (404, "", "not_found"),
        (408, "", "timeout"),
        (413, "", "invalid_request"),
        (422, "", "invalid_request"),
        (429, "slow down", "rate_limited"),
        (429, "insufficient_quota", "quota_exceeded"),
        (500, "", "server_error"),
        (503, "", "server_error"),
        (504, "", "timeout"),
        (202, "", "invalid_response"),
    ])
    def test_status(self, http, status, detail, reason):
        assert classify_status(status, detail) == reason
        http.reply(status=status, content=detail.encode())
        with pytest.raises(ProviderError) as caught:
            post_xai("stt", FAKE_KEY, 1.0)
        assert (caught.value.reason, caught.value.status_code) == (reason, status)
        assert len(http.requests) == 1

    @pytest.mark.parametrize("failure,reason", [
        (requests.exceptions.ReadTimeout(), "timeout"),
        (requests.exceptions.ConnectTimeout(), "timeout"),
        (requests.exceptions.ConnectionError(), "connection_error"),
        (requests.exceptions.ChunkedEncodingError(), "connection_error"),
        (requests.exceptions.ContentDecodingError(), "invalid_response"),
        (requests.exceptions.InvalidURL(), "invalid_request"),
    ])
    def test_transport(self, http, failure, reason):
        http.replies.append(failure)
        with pytest.raises(ProviderError) as caught:
            post_xai("stt", FAKE_KEY, 1.0)
        assert caught.value.reason == reason
        assert len(http.requests) == 1

    @pytest.mark.parametrize("error,reason", [
        (ProviderError("empty_response", "x"), "empty_response"),
        (_status_error(429), "rate_limited"),
        (type("ClientError", (Exception,), {"code": 404})("x"), "not_found"),
        (RuntimeError("Error code: 401 - nope"), "auth_error"),
        (TimeoutError(), "timeout"),
        (type("APITimeoutError", (Exception,), {})("Request timed out."), "timeout"),
        (ConnectionResetError(), "connection_error"),
        (type("APIConnectionError", (Exception,), {})("Connection error."), "connection_error"),
        (ValueError("odd"), "provider_error"),
    ])
    def test_other_providers(self, error, reason):
        assert classify_error(error) == reason


class TestSTTFallback:
    @pytest.mark.parametrize("failure,reason", [
        ((429, b"slow down"), "rate_limited"),
        ((503, b"down"), "server_error"),
        ((200, b"nope"), "invalid_response"),
        ((200, b'{"text": 5}'), "invalid_response"),
        ((200, b'{"error": "rate limit reached"}'), "rate_limited"),
        (requests.exceptions.ReadTimeout(), "timeout"),
        (requests.exceptions.ConnectionError(), "connection_error"),
    ])
    async def test_falls_back_to_sidecar(self, http, perf, monkeypatch, failure, reason):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        http.replies.append(failure)
        sink = _sink()
        audio = io.BytesIO(_wav())
        sink._transcribe_sidecar = AsyncMock(return_value="toca música")
        assert await sink._transcribe_audio(audio, "prompt") == "toca música"
        sink._transcribe_sidecar.assert_awaited_once_with(audio, "prompt")
        assert len(http.requests) == 1
        (record,) = perf.records
        assert _outcome(record) == ("sidecar", "true", reason, "none", "true")
        assert (record["model"], record["text_len"]) == ("base", "11")

    async def test_sidecar_receives_utterance_id(self, http, perf):
        http.reply(status=500, content=b"down")
        seen = []
        session = _aiohttp_session(body={"text": "oi"}, handler=lambda _, kwargs: seen.append(kwargs["headers"]))
        with utterance_scope("shared"), patch("aiohttp.ClientSession", return_value=session):
            assert await _sink()._transcribe_audio(io.BytesIO(_wav())) == "oi"
        assert seen == [{"X-Utterance-Id": "shared"}]

    async def test_both_fail(self, http, perf):
        http.reply(status=503, content=b"down")
        with patch("aiohttp.ClientSession", return_value=_aiohttp_session(status=500)):
            assert await _sink()._transcribe_audio(io.BytesIO(_wav())) is None
        assert _outcome(perf.records[0]) == ("sidecar", "true", "server_error", "http_500", "false")

    async def test_missing_key(self, http, perf, monkeypatch):
        monkeypatch.delenv("XAI_API_KEY")
        sink = _sink()
        sink._transcribe_sidecar = AsyncMock(return_value="oi")
        assert await sink._transcribe_audio(io.BytesIO(_wav())) == "oi"
        assert perf.records[0]["fallback_reason"] == "missing_key"

    async def test_silence_is_not_a_failure(self, http, perf):
        http.reply({"text": ""})
        sink = _sink()
        sink._transcribe_sidecar = AsyncMock()
        assert await sink._transcribe_audio(io.BytesIO(_wav())) is None
        sink._transcribe_sidecar.assert_not_awaited()
        assert _outcome(perf.records[0]) == ("xai", "false", "none", "none", "true")

    async def test_unexpected_error_keeps_old_behavior(self, perf):
        sink = _sink()
        sink._transcribe_sidecar = AsyncMock()
        with patch("features.voice.voice_commands.transcribe_xai", side_effect=KeyError("x")):
            assert await sink._transcribe_audio(io.BytesIO(_wav())) is None
        sink._transcribe_sidecar.assert_not_awaited()
        assert perf.records[0]["error"] == "KeyError"


def _piper(tmp_path):
    path = tmp_path / "piper.wav"
    path.write_bytes(_wav(700))
    piper = MagicMock(model_path="/models/pt_BR-faber-medium.onnx")
    piper.generate_speech.return_value = str(path)
    return piper


class TestTTSFallback:
    @pytest.mark.parametrize("failure,reason", [
        ((404, b"unknown voice"), "not_found"),
        ((200, b""), "invalid_response"),
        ((200, b'{"error": "x"}'), "invalid_response"),
        (requests.exceptions.ReadTimeout(), "timeout"),
    ])
    async def test_falls_back_to_piper(self, http, perf, tmp_path, failure, reason):
        http.replies.append(failure)
        piper = _piper(tmp_path)
        music_bot = _music_bot()
        with patch("features.tts.tts_handler.discord.FFmpegPCMAudio") as player:
            result = await _speak("xai", {"xai": XAITTSClient(FAKE_KEY, piper)}, music_bot=music_bot)
        assert result == {"success": True, "message": "Speaking with Piper..."}
        assert player.call_args.args[0] == str(tmp_path / "piper.wav")
        music_bot.join_voice_channel.return_value.play.assert_called_once()
        (record,) = perf.stage("tts")
        assert _outcome(record) == ("piper", "true", reason, "none", "true")
        assert (record["model"], record["audio_out_ms"]) == ("pt_BR-faber-medium", "700")
        assert perf.stage("playback")[0]["utterance_id"] == record["utterance_id"]

    async def test_success_skips_piper(self, http, perf, tmp_path):
        http.reply(content=_wav())
        piper = _piper(tmp_path)
        with patch("features.tts.tts_handler.discord.FFmpegPCMAudio"):
            result = await _speak("xai", {"xai": XAITTSClient(FAKE_KEY, piper)})
        assert result["message"] == "Speaking with xAI..."
        piper.generate_speech.assert_not_called()

    async def test_both_fail(self, http, perf, tmp_path):
        http.reply(status=500, content=b"down")
        piper = _piper(tmp_path)
        piper.generate_speech.side_effect = RuntimeError("TTS generation timed out")
        with pytest.raises(RuntimeError):
            await _speak("xai", {"xai": XAITTSClient(FAKE_KEY, piper)})
        (record,) = perf.records
        assert _outcome(record) == ("piper", "true", "server_error", "timeout", "false")

    async def test_local_errors_do_not_fall_back(self, http, perf, tmp_path):
        http.reply(content=_wav())
        piper = _piper(tmp_path)
        with patch("features.tts.xai_tts.ensure_output_path", side_effect=OSError("disk full")):
            with pytest.raises(OSError):
                await _speak("xai", {"xai": XAITTSClient(FAKE_KEY, piper)})
        piper.generate_speech.assert_not_called()
        assert _outcome(perf.records[0]) == ("xai", "false", "none", "OSError", "false")

    @pytest.mark.parametrize("has_fallback,expected", [
        (True, TTS_SPEAK_TIMEOUT + XAI_TTS_TIMEOUT),
        (False, TTS_SPEAK_TIMEOUT),
    ])
    def test_speak_route_waits_for_fallback(self, tmp_path, has_fallback, expected):
        client = XAITTSClient(FAKE_KEY, _piper(tmp_path) if has_fallback else None)
        app, set_loop = create_flask_app(
            MagicMock(), MagicMock(), MagicMock(), None, MagicMock(), tts_providers={"xai": client}
        )
        set_loop(MagicMock())
        future = MagicMock()
        future.result.return_value = {"success": True}
        with patch("flask_routes.asyncio.run_coroutine_threadsafe", return_value=future):
            response = app.test_client().post("/tts/speak", json={"guild_id": 1, "channel_id": 2, "text": "oi"})
        assert response.status_code == 200
        future.result.assert_called_once_with(timeout=expected)


class TestChatFallback:
    @pytest.mark.parametrize("failure,reason", [
        ((401, b"no"), "auth_error"),
        ((429, b"slow"), "rate_limited"),
        ((200, b"nope"), "invalid_response"),
        ((200, b'{"output": ["x"]}'), "invalid_response"),
        ((200, b'{"output": []}'), "empty_response"),
        ((200, b'{"status": "failed"}'), "server_error"),
        ((200, b'{"error": {"code": "server_error"}}'), "server_error"),
        ((200, b'{"error": {"code": "insufficient_quota"}}'), "quota_exceeded"),
        (requests.exceptions.ReadTimeout(), "timeout"),
    ])
    async def test_voice_reply_falls_back(self, http, perf, failure, reason):
        http.replies.append(failure)
        provider = _openai(_completion(REPLY))
        sink = _sink(chatbot=_chatbot(("openai", provider)))
        await sink._handle_listening_mode(_member(), "qual a capital")
        sink._get_text_channel().send.assert_awaited_once_with(REPLY)
        (record,) = perf.stage("llm")
        assert _outcome(record) == ("openai", "true", reason, "none", "true")
        assert record["model"] == "gpt-4o-mini"
        assert provider.seen[0]["max_tokens"] == 600
        assert len(http.requests) == 1

    async def test_success_keeps_xai(self, http, perf):
        http.reply(_text_reply("Oi!"))
        provider = _openai()
        with voice_stage("llm", "xai"):
            assert await _chatbot(("openai", provider)).generate_response("oi") == "Oi!"
        assert not provider.seen
        assert perf.records[0]["fallback"] == "false"

    async def test_chain_moves_to_next_provider(self, http, perf):
        http.reply(status=503, content=b"down")
        first = _openai(_status_error(429))
        second = _openai(SimpleNamespace(choices=[]))
        third = _openai(_completion(REPLY))
        chatbot = _chatbot(("zhipu", first), ("gemini", second), ("openai", third))
        with voice_stage("llm", "xai"):
            assert await chatbot.generate_response("oi") == REPLY
        assert _outcome(perf.records[0]) == ("openai", "true", "server_error,rate_limited,empty_response", "none", "true")

    async def test_exhausted_chain(self, http, perf):
        http.reply(status=503, content=b"down")
        chatbot = _chatbot(("openai", _openai(_status_error(401))))
        with voice_stage("llm", "xai"):
            assert await chatbot.generate_response("oi") == ERROR_REPLY
        assert _outcome(perf.records[0]) == ("openai", "true", "server_error", "http_401", "false")

    async def test_next_turn_tries_xai_again(self, http):
        http.reply(status=503, content=b"down")
        http.reply(_text_reply("Voltei."))
        chatbot = _chatbot()
        assert await chatbot.generate_response("oi") == REPLY
        assert await chatbot.generate_response("oi") == "Voltei."

    async def test_unexpected_xai_error_is_not_masked(self, http):
        provider = _openai()
        chatbot = _chatbot(("openai", provider))
        chatbot._make_api_request = AsyncMock(side_effect=KeyError("bug"))
        assert await chatbot.generate_response("oi") == ERROR_REPLY
        assert not provider.seen

    async def test_invalid_tool_arguments_fall_back_before_any_tool_runs(self, http):
        reply = _tool_reply("c1", "MusicStop", '{"guild_id": 1}')
        reply["output"] += _tool_reply("c2", "MusicSkip", "{broken")["output"]
        http.reply(reply)
        stop = AsyncMock(return_value={"success": True})
        text, calls = await _chatbot().generate_response_with_tools("para", guild_id=1, app_functions={"stop_music": stop})
        assert (text, calls) == (REPLY, [])
        stop.assert_not_awaited()

    async def test_tool_call_without_name_falls_back(self, http):
        http.reply(_tool_reply("c1", "", "{}"))
        assert await _chatbot().generate_response_with_tools("para") == (REPLY, [])

    async def test_concurrent_turns_are_isolated(self):
        chatbot = _chatbot(("openai", _openai(_completion(REPLY))))

        async def route(messages, max_tokens=1000, tools=None):
            if messages[-1]["content"] == "falha":
                raise ProviderError("server_error", "down")
            await asyncio.sleep(0.01)
            return _completion("xai ok")

        chatbot._make_api_request = route
        assert await asyncio.gather(chatbot.generate_response("falha"), chatbot.generate_response("ok")) == [REPLY, "xai ok"]


class TestNoRepeatedSideEffects:
    async def test_handoff_carries_results_and_withholds_done_actions(self, http):
        first = _tool_reply("c1", "MusicPlay", '{"guild_id": 1, "channel_id": 2, "query": "abc"}')
        first["output"].insert(0, {"type": "reasoning", "summary": []})
        http.reply(first)
        http.reply(status=503, content=b"down")
        provider = _openai(_completion(REPLY))
        play = AsyncMock(return_value={"success": True, "message": "Tocando abc"})
        chatbot = _chatbot(("openai", provider))
        chatbot.bot = create_caller_bot(1, 3, 2)
        text, calls = await chatbot.generate_response_with_tools(
            "toca abc", guild_id=1, channel_id=2, user_id=3, app_functions={"play_music": play}
        )
        assert text == REPLY
        assert [call["tool"] for call in calls] == ["MusicPlay"]
        play.assert_awaited_once()
        seen = provider.seen[0]
        assert [set(message) for message in seen["messages"]] == [{"role", "content"}, {"role", "content"}]
        assert "Tocando abc" in seen["messages"][-1]["content"]
        names = _tool_names(seen)
        assert not names & {"MusicPlay", "MusicSpotifyPlay"}
        assert {"MusicVolume", "GET_MusicQueue"} <= names

    @pytest.mark.parametrize("repeat,expected", [
        (_completion(calls=[("MusicSkip", {"guild_id": 1})]), "Ação executada."),
        (_completion(REPLY, calls=[("MusicSkip", {"guild_id": 1})]), REPLY),
        (_completion(calls=[("MusicSkip", {"guild_id": 1}), ("MusicPause", {"guild_id": 1})]), REPLY),
        (_completion('MusicSkip {"guild_id": 1}'), "Ação executada."),
        (_completion('MusicSkip {"guild_id": 1}', calls=[("MusicSkip", {"guild_id": 1})]), "Ação executada."),
    ])
    async def test_repeated_action_is_not_executed(self, http, repeat, expected):
        http.reply(_tool_reply("c1", "MusicSkip", '{"guild_id": 1}'))
        http.reply(status=500, content=b"down")
        skip = AsyncMock(return_value={"success": True})
        provider = _openai(repeat, _completion(REPLY))
        text, _ = await _chatbot(("openai", provider)).generate_response_with_tools(
            "pula", guild_id=1,
            app_functions={"skip_music": skip, "pause_music": AsyncMock(return_value={"success": True})},
        )
        assert text == expected
        skip.assert_awaited_once_with(1)

    async def test_rephrased_message_is_not_sent_twice(self, http):
        http.reply(_tool_reply("c1", "SEND_Mensagem", '{"channel_id": 2, "text": "original"}'))
        http.reply(status=500, content=b"down")
        channel = MagicMock(spec=discord.TextChannel, id=2, send=AsyncMock())
        provider = _openai(_completion(calls=[("SEND_Mensagem", {"channel_id": 2, "text": "outra"})]), _completion(""))
        chatbot = _chatbot(("openai", provider))
        chatbot.bot = create_caller_bot(1, 3, text_channels=[channel])
        text, calls = await chatbot.generate_response_with_tools("manda", guild_id=1, channel_id=2, user_id=3)
        channel.send.assert_awaited_once_with("original")
        assert text == "original"
        assert [call["parameters"]["text"] for call in calls] == ["original"]

    async def test_new_actions_and_lookups_still_run(self, http):
        http.reply(_tool_reply("c1", "GET_MusicQueue", '{"guild_id": 1}'))
        http.reply(_tool_reply("c2", "MusicSkip", '{"guild_id": 1}'))
        http.reply(status=500, content=b"down")
        queue = AsyncMock(return_value={"queue": []})
        skip = AsyncMock(return_value={"success": True})
        volume = AsyncMock(return_value={"success": True})
        provider = _openai(
            _completion(calls=[("GET_MusicQueue", {"guild_id": 1}), ("MusicVolume", {"guild_id": 1, "volume": 30})]),
            _completion(REPLY),
        )
        text, _ = await _chatbot(("openai", provider)).generate_response_with_tools(
            "pula e volume 30", guild_id=1,
            app_functions={"get_queue": queue, "skip_music": skip, "set_volume": volume},
        )
        assert text == REPLY
        assert queue.await_count == 2
        volume.assert_awaited_once_with(1, 30)
        assert provider.seen[1]["messages"][-1]["role"] == "tool"

    async def test_second_handoff_keeps_every_action(self, http):
        http.reply(_tool_reply("c1", "MusicSkip", '{"guild_id": 1}'))
        http.reply(status=500, content=b"down")
        first = _openai(_completion(calls=[("MusicPause", {"guild_id": 1})]), _status_error(500))
        second = _openai(_completion(calls=[("MusicPause", {"guild_id": 1})]), _completion(REPLY))
        skip = AsyncMock(return_value={"success": True})
        pause = AsyncMock(return_value={"success": True})
        await _chatbot(("zhipu", first), ("openai", second)).generate_response_with_tools(
            "pula e pausa", guild_id=1, app_functions={"skip_music": skip, "pause_music": pause}
        )
        skip.assert_awaited_once()
        pause.assert_awaited_once()
        assert second.seen[0]["messages"][-1]["content"].count("FERRAMENTAS JÁ EXECUTADAS") == 1

    async def test_rejected_action_can_be_corrected(self, http):
        http.reply(_tool_reply("c1", "MusicSkip", '{"guild_id": 1}'))
        http.reply(status=500, content=b"down")
        skip = AsyncMock(side_effect=[{"success": False, "error": "No music playing"}, {"success": True}])
        provider = _openai(_completion(calls=[("MusicSkip", {"guild_id": 1})]), _completion(REPLY))
        await _chatbot(("openai", provider)).generate_response_with_tools(
            "pula", guild_id=1, app_functions={"skip_music": skip}
        )
        assert skip.await_count == 2

    @pytest.mark.parametrize("outcome", [RuntimeError("socket closed"), None])
    async def test_ambiguous_outcome_is_not_repeated(self, http, outcome):
        http.reply(_tool_reply("c1", "MusicSkip", '{"guild_id": 1}'))
        http.reply(status=500, content=b"down")
        skip = AsyncMock(side_effect=[outcome])
        provider = _openai(_completion(calls=[("MusicSkip", {"guild_id": 1})]), _completion(REPLY))
        await _chatbot(("openai", provider)).generate_response_with_tools(
            "pula", guild_id=1, app_functions={"skip_music": skip}
        )
        skip.assert_awaited_once()

    async def test_auto_join_is_not_repeated(self, http):
        http.reply(_tool_reply("c1", "GET_UserVoiceChannel", '{"guild_id": 1, "user_id": 3}'))
        http.reply(status=500, content=b"down")
        lookup = AsyncMock(return_value={"success": True, "in_voice_channel": True, "channel_id": 2})
        provider = _openai(
            _completion(calls=[("GET_UserVoiceChannel", {"guild_id": 1, "user_id": 3})]), _completion(REPLY)
        )
        chatbot = _chatbot(("openai", provider))
        chatbot.bot = create_caller_bot(1, 3, 2)
        chatbot.music_bot = MagicMock(join_voice_channel=AsyncMock(side_effect=RuntimeError("lost")))
        await chatbot.generate_response_with_tools(
            "entra no canal de voz", guild_id=1, user_id=3, app_functions={"get_user_voice_channel": lookup}
        )
        chatbot.music_bot.join_voice_channel.assert_awaited_once_with(1, 2)

    async def test_empty_reply_after_tools_is_kept(self, http):
        http.reply(_tool_reply("c1", "MusicStop", '{"guild_id": 1}'))
        http.reply({"status": "completed", "output": []})
        provider = _openai()
        text, _ = await _chatbot(("openai", provider)).generate_response_with_tools(
            "para", guild_id=1, app_functions={"stop_music": AsyncMock(return_value={"success": True})}
        )
        assert text == "Ação executada."
        assert not provider.seen


class TestFallbackProviders:
    def test_sdk_retries_are_off(self):
        openai_bot = OpenAIChatbot("sk-test")
        zhipu_bot = ZhipuChatbot("zhipu-test")
        gemini_bot = GeminiChatbot("gemini-test")
        chatbot = XAIChatbot(FAKE_KEY)
        names = chatbot.set_fallback_providers([("zhipu", zhipu_bot), ("gemini", gemini_bot), ("openai", openai_bot)])
        assert names == ["zhipu", "gemini", "openai"]
        for bot in (openai_bot, zhipu_bot):
            assert (bot.client.max_retries, bot.client.timeout) == (0, XAI_CHAT_TIMEOUT)
        options = gemini_bot.client._api_client._http_options
        assert (options.timeout, options.retry_options.attempts) == (XAI_CHAT_TIMEOUT * 1000, 1)

    def test_unconfigurable_provider_is_skipped(self):
        broken = MagicMock()
        broken.limit_to_single_attempt.side_effect = RuntimeError("boom")
        assert XAIChatbot(FAKE_KEY).set_fallback_providers([("zhipu", broken)]) == []

    @pytest.mark.parametrize("factory", [ZhipuChatbot, GeminiChatbot])
    @pytest.mark.parametrize("error,attempts", [(_status_error(401), 1), (TimeoutError(), 1), (_status_error(404), 2)])
    async def test_model_search_stops_on_provider_wide_errors(self, factory, error, attempts):
        bot = factory("test-key")
        bot.limit_to_single_attempt(XAI_CHAT_TIMEOUT)
        bot._make_sync_api_request = MagicMock(side_effect=[error, _completion(REPLY)])
        if attempts == 1:
            with pytest.raises(type(error)):
                await bot._make_api_request([])
        else:
            await bot._make_api_request([])
        assert bot._make_sync_api_request.call_count == attempts

    async def test_gemini_tool_calls_run_through_handoff(self, http):
        def gemini(part):
            return normalize_gemini_response_to_openai_like(types.GenerateContentResponse(candidates=[
                types.Candidate(content=types.Content(role="model", parts=[part]), finish_reason="STOP"),
            ]))

        http.reply(status=500, content=b"down")
        bot = GeminiChatbot("gemini-test")
        bot._make_sync_api_request = MagicMock(side_effect=[
            gemini(types.Part.from_function_call(name="MusicStop", args={"guild_id": 1.0})),
            gemini(types.Part.from_text(text=REPLY)),
        ])
        stop = AsyncMock(return_value={"success": True})
        text, _ = await _chatbot(("gemini", bot)).generate_response_with_tools(
            "para", guild_id=1, app_functions={"stop_music": stop}
        )
        assert text == REPLY
        stop.assert_awaited_once_with(1)


class TestStartup:
    def test_registers_runtime_fallbacks(self):
        piper = MagicMock()
        with patch("features.tts.piper_tts.PiperTTS", return_value=piper):
            app = _boot(MODEL_PROVIDER="xai", TTS_PROVIDER="xai", XAI_API_KEY=FAKE_KEY,
                        ZHIPU_API_KEY="your_zhipu_api_key_here", GEMINI_API_KEY="gemini-test", OPENAI_API_KEY="sk-test")
        assert [name for name, _ in app.chatbot.fallback_providers] == ["gemini", "openai"]
        assert app.tts_providers["xai"].fallback_client is piper
        assert "piper" not in app.tts_providers

    def test_boots_without_fallbacks(self, caplog):
        with patch("features.tts.piper_tts.PiperTTS", side_effect=RuntimeError("Piper executable not found")):
            app = _boot(MODEL_PROVIDER="xai", TTS_PROVIDER="xai", XAI_API_KEY=FAKE_KEY)
        assert app.chatbot.fallback_providers == []
        assert app.tts_providers["xai"].fallback_client is None
        assert "no runtime fallback" in caplog.text
