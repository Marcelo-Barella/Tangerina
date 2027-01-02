import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import discord
import pytest
from google.genai import types

from chatbot.gemini_integration import GeminiChatbot, convert_tools_to_gemini_format
from chatbot.model_helper import build_tool_mapping, build_tools_schema
from chatbot.openai_integration import OpenAIChatbot
from chatbot.tool_access import CALLER_TOOLS, VOICE_CHANNEL_TOOLS
from chatbot.xai_integration import XAIChatbot
from chatbot.zhipu_integration import ZhipuChatbot
from flask_routes import create_flask_app
from tests.unit.test_app_startup import _cleanup_app_import_stubs
from tests.unit.test_voice_perf import _sink
from tests.unit.test_xai_provider import FakeHTTP, _boot, _text_reply

pytestmark = pytest.mark.unit

GUILD, OTHER_GUILD = 1, 777
USER, OTHER_USER = 7, 888
VOICE, OTHER_VOICE = 20, 999
TEXT, OTHER_TEXT = 30, 666
FORGED = {"guild_id": OTHER_GUILD, "user_id": OTHER_USER, "channel_id": OTHER_VOICE}

APP_TOOLS = {
    "GET_UserVoiceChannel": ({}, "get_user_voice_channel", (GUILD, USER)),
    "LeaveChannel": ({}, "leave_music", (GUILD,)),
    "MusicLeave": ({}, "leave_music", (GUILD,)),
    "MusicPlay": ({"query": "abc"}, "play_music", (GUILD, VOICE, "abc")),
    "MusicSpotifyPlay": ({"spotify_uri": "spotify:track:1"}, "play_spotify_music", (GUILD, VOICE, "spotify:track:1")),
    "MusicStop": ({}, "stop_music", (GUILD,)),
    "MusicSkip": ({}, "skip_music", (GUILD,)),
    "MusicPause": ({}, "pause_music", (GUILD,)),
    "MusicResume": ({}, "resume_music", (GUILD,)),
    "MusicVolume": ({"volume": 40}, "set_volume", (GUILD, 40)),
    "GET_MusicQueue": ({}, "get_queue", (GUILD, None, "all", 0, True)),
    "TTSSpeak": ({"text": "oi"}, "speak_tts", (GUILD, VOICE, "oi")),
}
GUILD_TOOLS = [*APP_TOOLS, "GET_Canais", "EnterChannel", "SEND_Mensagem"]
WRITABLE = {"view_channel": True, "send_messages": True}


def _not_found():
    return discord.NotFound(MagicMock(status=404, reason="Not Found"), "missing")


def _channel(kind, channel_id, guild, **permissions):
    channel = MagicMock(spec=kind)
    channel.id = channel_id
    channel.name = f"canal-{channel_id}"
    channel.guild = guild
    channel.type = kind.__name__
    channel.permissions_for = MagicMock(return_value=discord.Permissions(**permissions))
    if kind is not discord.CategoryChannel:
        channel.send = AsyncMock()
    if kind in (discord.VoiceChannel, discord.StageChannel):
        channel.voice_states = {}
    if kind is discord.Thread:
        channel.locked = False
        channel.is_private = MagicMock(return_value=False)
        channel.fetch_member = AsyncMock()
    return channel


def _guild(guild_id, user_id, voice_id, text_id):
    guild = MagicMock()
    guild.id = guild_id
    guild.member = MagicMock(id=user_id)
    guild.voice = _channel(discord.VoiceChannel, voice_id, guild, **WRITABLE, connect=True)
    guild.voice.voice_states = {user_id: MagicMock()}
    guild.voice_channels = [guild.voice]
    guild.stage_channels = []
    guild.text = _channel(discord.TextChannel, text_id, guild, **WRITABLE)
    guild.channels_by_id = {voice_id: guild.voice, text_id: guild.text}
    guild.get_channel_or_thread = MagicMock(side_effect=guild.channels_by_id.get)
    guild.get_member = MagicMock(return_value=MagicMock(id=user_id))

    async def fetch_member(member_id):
        if member_id != user_id:
            raise _not_found()
        return guild.member

    guild.fetch_member = AsyncMock(side_effect=fetch_member)
    return guild


@pytest.fixture
def world():
    guild = _guild(GUILD, USER, VOICE, TEXT)
    other = _guild(OTHER_GUILD, OTHER_USER, OTHER_VOICE, OTHER_TEXT)
    guilds = {GUILD: guild, OTHER_GUILD: other}
    channels = {**guild.channels_by_id, **other.channels_by_id}
    bot = MagicMock()
    bot.get_guild = MagicMock(side_effect=guilds.get)
    bot.get_channel = MagicMock(side_effect=channels.get)
    voice_client = MagicMock()
    voice_client.channel.name = "Geral"
    music_bot = MagicMock(join_voice_channel=AsyncMock(return_value=voice_client))
    functions = {name: AsyncMock(return_value={"success": True}) for _, name, _ in APP_TOOLS.values()}
    return SimpleNamespace(guild=guild, other=other, bot=bot, music_bot=music_bot, functions=functions)


@pytest.fixture
def http():
    fake = FakeHTTP()
    with patch("requests.adapters.HTTPAdapter.send", side_effect=fake.send):
        yield fake


def _attach(chatbot, world):
    chatbot.bot = world.bot
    chatbot.music_bot = world.music_bot
    return chatbot


def _completion(content=None, calls=()):
    tool_calls = [
        SimpleNamespace(id=f"c{index}", function=SimpleNamespace(name=name, arguments=arguments))
        for index, (name, arguments) in enumerate(calls)
    ]
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(finish_reason="tool_calls" if calls else "stop", message=message)])


def _gemini(*parts):
    return types.GenerateContentResponse(candidates=[
        types.Candidate(content=types.Content(role="model", parts=list(parts)), finish_reason="STOP"),
    ])


def _provider(name, http, calls=(), text="Feito."):
    if name == "xai":
        if calls:
            http.reply({"status": "completed", "output": [
                {"type": "function_call", "call_id": f"c{index}", "name": tool, "arguments": json.dumps(params)}
                for index, (tool, params) in enumerate(calls)
            ]})
        http.reply(_text_reply(text))
        return XAIChatbot("xai-test")
    if name == "gemini":
        chatbot = GeminiChatbot("gemini-test")
        replies = [_gemini(types.Part.from_text(text=text))]
        if calls:
            replies.insert(0, _gemini(*[types.Part.from_function_call(name=tool, args=params) for tool, params in calls]))
        chatbot.client = MagicMock()
        chatbot.client.models.generate_content.side_effect = replies
        return chatbot
    chatbot = {"openai": OpenAIChatbot, "zhipu": ZhipuChatbot}[name]("test-key")
    replies = [_completion(text)]
    if calls:
        replies.insert(0, _completion(calls=[(tool, json.dumps(params)) for tool, params in calls]))
    chatbot.client = MagicMock()
    chatbot.client.chat.completions.create.side_effect = replies
    return chatbot


def _forged_calls():
    calls = [(tool, {**FORGED, **params}) for tool, (params, _, _) in APP_TOOLS.items()]
    calls += [("GET_Canais", dict(FORGED)), ("EnterChannel", dict(FORGED))]
    calls.append(("SEND_Mensagem", {**FORGED, "channel_id": OTHER_TEXT, "text": "oi"}))
    return calls


def _assert_bound(world, executed):
    for tool, (params, function, expected) in APP_TOOLS.items():
        world.functions[function].assert_any_await(*expected)
    for function in world.functions.values():
        assert all(call.args[0] == GUILD for call in function.await_args_list)
    world.music_bot.join_voice_channel.assert_awaited_once_with(GUILD, VOICE)
    results = {call["tool"]: call for call in executed}
    assert [channel["id"] for channel in results["GET_Canais"]["result"]["channels"]] == [VOICE]
    assert results["SEND_Mensagem"]["result"]["success"] is False
    world.other.text.send.assert_not_awaited()
    for tool, call in results.items():
        assert "guild_id" not in call["parameters"] and "user_id" not in call["parameters"]
        assert tool == "SEND_Mensagem" or "channel_id" not in call["parameters"]


async def _call(world, tool, params, guild_id=GUILD, user_id=USER, channel_id=TEXT):
    chatbot = _attach(XAIChatbot("xai-test"), world)
    return await chatbot._call_tool(tool, dict(params), world.functions, guild_id, channel_id, user_id)


async def _send(world, channel_id=TEXT, **context):
    return await _call(world, "SEND_Mensagem", {"channel_id": channel_id, "text": "oi"}, **context)


def _params(tool):
    if tool == "SEND_Mensagem":
        return {"channel_id": TEXT, "text": "oi"}
    return {**FORGED, **APP_TOOLS.get(tool, ({},))[0]}


def _assert_nothing_ran(world):
    for function in world.functions.values():
        function.assert_not_awaited()
    world.music_bot.join_voice_channel.assert_not_awaited()
    world.guild.text.send.assert_not_awaited()


class TestSchema:
    def test_every_tool_is_covered(self):
        assert set(build_tool_mapping(build_tools_schema())) == {*GUILD_TOOLS, "WebSearch"}

    @pytest.mark.parametrize("tool", GUILD_TOOLS)
    def test_schema_has_no_caller_ids(self, tool):
        spec = build_tool_mapping(build_tools_schema())[tool]
        exposed = set(spec["properties"]) | set(spec["required"])
        hidden = {"guild_id", "user_id"} | (set() if tool == "SEND_Mensagem" else {"channel_id"})
        assert not exposed & hidden

    def test_prompt_no_longer_asks_for_ids(self):
        prompt = XAIChatbot("xai-test")._build_messages("oi", None, 123456, TEXT, USER)[0]["content"]
        assert "123456" not in prompt
        assert "requerem guild_id" not in prompt
        assert f"(user_id): {USER}" in prompt

    def test_gemini_omits_empty_parameters(self):
        declarations = {d.name: d for d in convert_tools_to_gemini_format(build_tools_schema())[0].function_declarations}
        assert declarations["MusicStop"].parameters is None
        assert set(declarations["MusicPlay"].parameters.properties) == {"query"}


class TestBinding:
    @pytest.mark.parametrize("tool", APP_TOOLS)
    async def test_forged_ids_are_ignored(self, world, tool):
        params, function, expected = APP_TOOLS[tool]
        assert (await _call(world, tool, {**FORGED, **params}))["success"]
        world.functions[function].assert_awaited_once_with(*expected)

    @pytest.mark.parametrize("tool", APP_TOOLS)
    async def test_ids_are_bound_without_model_input(self, world, tool):
        params, function, expected = APP_TOOLS[tool]
        assert (await _call(world, tool, params))["success"]
        world.functions[function].assert_awaited_once_with(*expected)

    async def test_get_canais_lists_only_caller_guild(self, world):
        result = await _call(world, "GET_Canais", FORGED)
        assert [channel["id"] for channel in result["channels"]] == [VOICE]

    async def test_enter_channel_joins_caller_channel(self, world):
        result = await _call(world, "EnterChannel", FORGED)
        assert result["channel_id"] == VOICE
        world.music_bot.join_voice_channel.assert_awaited_once_with(GUILD, VOICE)

    async def test_stage_channel_is_resolved(self, world):
        stage = _channel(discord.StageChannel, 21, world.guild)
        stage.voice_states = {USER: MagicMock()}
        world.guild.voice.voice_states = {}
        world.guild.stage_channels = [stage]
        await _call(world, "EnterChannel", {})
        world.music_bot.join_voice_channel.assert_awaited_once_with(GUILD, 21)

    @pytest.mark.parametrize("tool", GUILD_TOOLS)
    async def test_turn_without_guild_is_refused(self, world, tool):
        assert (await _call(world, tool, _params(tool), guild_id=None))["success"] is False
        _assert_nothing_ran(world)

    @pytest.mark.parametrize("tool", sorted(CALLER_TOOLS))
    async def test_turn_without_user_is_refused(self, world, tool):
        assert (await _call(world, tool, _params(tool), user_id=None))["success"] is False
        _assert_nothing_ran(world)

    @pytest.mark.parametrize("tool", sorted(VOICE_CHANNEL_TOOLS))
    async def test_caller_outside_voice_is_refused(self, world, tool):
        world.guild.voice.voice_states = {OTHER_USER: MagicMock()}
        assert (await _call(world, tool, _params(tool)))["success"] is False
        _assert_nothing_ran(world)

    async def test_web_search_still_works_without_guild(self, world):
        chatbot = XAIChatbot("xai-test", web_search_service=SimpleNamespace(search=lambda query: {"success": True}))
        assert (await chatbot._call_tool("WebSearch", {"query": "clima"}, {}))["success"]

    async def test_auto_join_uses_turn_context(self, world):
        chatbot = _attach(XAIChatbot("xai-test"), world)
        executed = [{"tool": "GET_UserVoiceChannel", "result": {
            "success": True, "in_voice_channel": True, "guild_id": OTHER_GUILD, "channel_id": OTHER_VOICE,
        }}]
        await chatbot._auto_enter_voice_if_needed("entra no canal de voz", executed, {}, GUILD, USER)
        world.music_bot.join_voice_channel.assert_awaited_once_with(GUILD, VOICE)


class TestSendMessage:
    async def test_writable_channel_in_same_guild(self, world):
        assert (await _send(world))["success"]
        world.guild.text.permissions_for.assert_called_once_with(world.guild.member)
        world.guild.text.send.assert_awaited_once_with("oi")

    async def test_missing_channel_defaults_to_current(self, world):
        assert (await _call(world, "SEND_Mensagem", {"text": "oi"}))["success"]
        world.guild.text.send.assert_awaited_once_with("oi")

    async def test_other_guild_channel_is_refused(self, world):
        result = await _call(world, "SEND_Mensagem", {**FORGED, "channel_id": OTHER_TEXT, "text": "oi"})
        assert result["success"] is False
        world.other.text.send.assert_not_awaited()

    async def test_channel_owned_by_other_guild_is_refused(self, world):
        world.guild.channels_by_id[OTHER_TEXT] = world.other.text
        assert (await _send(world, OTHER_TEXT))["success"] is False
        world.other.text.send.assert_not_awaited()

    async def test_unknown_guild_and_category_are_refused(self, world):
        assert (await _send(world, guild_id=5))["success"] is False
        world.guild.channels_by_id[40] = _channel(discord.CategoryChannel, 40, world.guild, **WRITABLE)
        assert (await _send(world, 40))["success"] is False

    @pytest.mark.parametrize("permissions", [{"view_channel": True}, {"send_messages": True}, {}])
    async def test_caller_without_permission_is_refused(self, world, permissions):
        world.guild.text.permissions_for.return_value = discord.Permissions(**permissions)
        assert (await _send(world))["success"] is False
        world.guild.text.send.assert_not_awaited()

    async def test_stale_cached_member_is_not_trusted(self, world):
        cached = world.guild.get_member(USER)
        world.guild.text.permissions_for.side_effect = (
            lambda member: discord.Permissions.all() if member is cached else discord.Permissions(view_channel=True)
        )
        assert (await _send(world))["success"] is False
        world.guild.fetch_member.assert_awaited_once_with(USER)
        world.guild.text.send.assert_not_awaited()

    async def test_unknown_member_is_refused(self, world):
        assert (await _send(world, user_id=OTHER_USER))["success"] is False
        world.guild.text.send.assert_not_awaited()

    async def test_unresolvable_permissions_are_refused(self, world):
        world.guild.text.permissions_for.side_effect = discord.ClientException("no parent")
        assert (await _send(world))["success"] is False

    @pytest.mark.parametrize("kind", [discord.VoiceChannel, discord.StageChannel])
    @pytest.mark.parametrize("connect", [True, False])
    async def test_voice_chat_requires_connect(self, world, kind, connect):
        world.guild.channels_by_id[41] = _channel(kind, 41, world.guild, **WRITABLE, connect=connect)
        assert (await _send(world, 41))["success"] is connect

    @pytest.mark.parametrize("permissions,locked,private,member,allowed", [
        ({"send_messages_in_threads": True}, False, False, False, True),
        ({"send_messages": True}, False, False, True, False),
        ({"send_messages_in_threads": True}, True, False, True, False),
        ({"send_messages_in_threads": True, "manage_threads": True}, True, True, False, True),
        ({"send_messages_in_threads": True}, False, True, True, True),
        ({"send_messages_in_threads": True}, False, True, False, False),
    ])
    async def test_thread_permissions(self, world, permissions, locked, private, member, allowed):
        thread = _channel(discord.Thread, 42, world.guild, view_channel=True, **permissions)
        thread.locked = locked
        thread.is_private.return_value = private
        if not member:
            thread.fetch_member.side_effect = _not_found()
        world.guild.channels_by_id[42] = thread
        assert (await _send(world, 42))["success"] is allowed
        assert thread.send.await_count == int(allowed)


async def _turn(chatbot, world):
    return await _attach(chatbot, world).generate_response_with_tools(
        "faz isso", [], GUILD, TEXT, USER, world.functions
    )


class TestExecutionPaths:
    @pytest.mark.parametrize("provider", ["xai", "openai", "zhipu", "gemini"])
    async def test_provider_tool_calls(self, world, http, provider):
        _, executed = await _turn(_provider(provider, http, _forged_calls()), world)
        _assert_bound(world, executed)

    @pytest.mark.parametrize("provider", ["openai", "zhipu", "gemini"])
    async def test_fallback_tool_calls(self, world, http, provider):
        http.reply(status=503, content=b"down")
        chatbot = XAIChatbot("xai-test")
        fallback = _provider(provider, http, _forged_calls())
        fallback.limit_to_single_attempt = MagicMock()
        chatbot.set_fallback_providers([(provider, fallback)])
        _, executed = await _turn(chatbot, world)
        _assert_bound(world, executed)

    @pytest.mark.parametrize("tool", APP_TOOLS)
    @pytest.mark.parametrize("form", ["{tool} {json}", "<tool_call>{tool}{xml}</tool_call>"])
    async def test_text_parsed_tool_calls(self, world, http, tool, form):
        params, function, expected = APP_TOOLS[tool]
        forged = {**FORGED, **params}
        xml = "".join(f"<arg_key>{key}</arg_key><arg_value>{value}</arg_value>" for key, value in forged.items())
        text = form.format(tool=tool, json=json.dumps(forged), xml=xml)
        await _turn(_provider("openai", http, text=text), world)
        world.functions[function].assert_awaited_once_with(*expected)

    async def test_text_parsed_enter_and_send(self, world, http):
        await _turn(_provider("openai", http, text=f"EnterChannel {json.dumps(FORGED)}"), world)
        world.music_bot.join_voice_channel.assert_awaited_once_with(GUILD, VOICE)
        await _turn(_provider("openai", http, text=f'SEND_Mensagem {{"channel_id": {OTHER_TEXT}, "text": "oi"}}'), world)
        world.other.text.send.assert_not_awaited()

    async def test_gemini_direct_function_call(self, world):
        chatbot = _attach(GeminiChatbot("gemini-test"), world)
        call = SimpleNamespace(function_call=types.FunctionCall(name="MusicStop", args=dict(FORGED)))
        tool, params = chatbot._parse_tool_call(call)
        await chatbot._call_tool(tool, params, world.functions, GUILD, TEXT, USER)
        world.functions["stop_music"].assert_awaited_once_with(GUILD)

    @pytest.mark.parametrize("arguments", ["", " ", "{}", "null"])
    async def test_empty_arguments_run_parameterless_tool(self, world, arguments):
        chatbot = OpenAIChatbot("test-key")
        chatbot._make_sync_api_request = MagicMock(side_effect=[_completion(calls=[("MusicStop", arguments)]), _completion("Feito.")])
        await _turn(chatbot, world)
        world.functions["stop_music"].assert_awaited_once_with(GUILD)

    async def test_gemini_call_without_arguments(self, world):
        chatbot = GeminiChatbot("gemini-test")
        chatbot.client = MagicMock()
        chatbot.client.models.generate_content.side_effect = [
            _gemini(types.Part(function_call=types.FunctionCall(name="MusicStop"))),
            _gemini(types.Part.from_text(text="Feito.")),
        ]
        await _turn(chatbot, world)
        world.functions["stop_music"].assert_awaited_once_with(GUILD)

    @pytest.mark.parametrize("text", ["<tool_call>MusicStop</tool_call>", "<tool_call>MusicStop\n</tool_call>",
                                      "MusicStop</tool_call>", "MusicStop\n</tool_call>", "MusicStop {}"])
    async def test_text_call_without_arguments(self, world, http, text):
        await _turn(_provider("zhipu", http, text=text), world)
        world.functions["stop_music"].assert_awaited_once_with(GUILD)

    @pytest.mark.parametrize("text", ["<tool_call>MusicPlay</tool_call>", "<tool_call>MusicStop agora</tool_call>"])
    def test_incomplete_text_call_is_ignored(self, text):
        assert XAIChatbot("xai-test")._parse_tool_call_from_text(text) is None

    async def test_voice_turn(self, world, http):
        calls = [("EnterChannel", dict(FORGED)), ("SEND_Mensagem", {**FORGED, "channel_id": OTHER_TEXT, "text": "oi"})]
        chatbot = _attach(_provider("openai", http, calls), world)
        chatbot.memory_manager = MagicMock(retrieve_context=AsyncMock(return_value=[]), store_conversation=AsyncMock())
        await _sink(chatbot=chatbot)._generate_chatbot_response(MagicMock(id=USER), "faz isso")
        world.music_bot.join_voice_channel.assert_awaited_once_with(GUILD, VOICE)
        world.other.text.send.assert_not_awaited()
        executed = chatbot.memory_manager.store_conversation.await_args.args[-1]
        assert [call["result"]["success"] for call in executed] == [True, False]

    async def test_http_chat_route_runs_no_tools(self, world, http):
        chatbot = _attach(_provider("openai", http, text=f"EnterChannel {json.dumps(FORGED)}"), world)
        app, set_loop = create_flask_app(world.bot, world.music_bot, MagicMock(), chatbot, AsyncMock())
        set_loop(asyncio.get_running_loop())
        payload = {"message": "entra", "guild_id": GUILD, "user_id": USER}
        response = await asyncio.to_thread(app.test_client().post, "/chatbot/message", json=payload)
        assert response.status_code == 200
        assert chatbot.client.chat.completions.create.call_args.kwargs["tools"] is None
        _assert_nothing_ran(world)

    async def test_discord_message_binds_author_and_guild(self, world, http):
        app_module = _boot(MODEL_PROVIDER="xai", XAI_API_KEY="xai-test")
        app_module.chatbot = _attach(_provider("openai", http, [("MusicStop", dict(FORGED))]), world)
        app_module.bot.process_commands = AsyncMock()
        app_module.music_service.stop_music = world.functions["stop_music"]
        message = MagicMock(content="tangerina para", guild=world.guild, channel=world.guild.text)
        message.author = MagicMock(id=USER, bot=False)
        handlers = {call.args[0].__name__: call.args[0] for call in app_module.bot.event.call_args_list}
        await handlers["on_message"](message)
        world.functions["stop_music"].assert_awaited_once_with(GUILD)
