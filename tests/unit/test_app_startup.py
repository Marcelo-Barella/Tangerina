import importlib
import sys
from types import ModuleType
from unittest.mock import MagicMock, patch

import pytest


def _install_app_stubs() -> None:
    importlib.import_module("chatbot.tool_access")
    for name in _STUBBED_MODULES:
        _stash_module(name)

    discord = MagicMock()
    discord.Intents = MagicMock()
    discord.Intents.default = MagicMock(return_value=MagicMock())
    commands = ModuleType("discord.ext.commands")
    commands.Bot = MagicMock(return_value=MagicMock())
    sys.modules["discord"] = discord
    sys.modules["discord.ext"] = ModuleType("discord.ext")
    sys.modules["discord.ext.commands"] = commands
    sys.modules["yt_dlp"] = MagicMock()
    dotenv_module = ModuleType("dotenv")
    dotenv_module.load_dotenv = MagicMock()
    sys.modules["dotenv"] = dotenv_module
    aiohttp_module = ModuleType("aiohttp")
    aiohttp_module.ClientSession = MagicMock()
    aiohttp_module.ClientTimeout = MagicMock()
    for exc_name in (
        "ClientConnectorError",
        "ClientOSError",
        "ServerDisconnectedError",
    ):
        setattr(
            aiohttp_module,
            exc_name,
            type(exc_name, (Exception,), {}),
        )
    aiohttp_module.FormData = MagicMock()
    sys.modules["aiohttp"] = aiohttp_module

    music_bot_module = ModuleType("features.music.music_bot")
    music_bot_module.MusicBot = MagicMock(return_value=MagicMock())
    music_bot_module.YTDLSource = MagicMock()
    sys.modules["features.music.music_bot"] = music_bot_module

    music_service_module = ModuleType("features.music.music_service")
    music_service_module.MusicService = MagicMock(return_value=MagicMock())
    music_service_module._resolve_voice_channel = MagicMock()
    sys.modules["features.music.music_service"] = music_service_module

    tts_handler_module = ModuleType("features.tts.tts_handler")
    tts_handler_module.speak_tts_unified = MagicMock()
    sys.modules["features.tts.tts_handler"] = tts_handler_module

    flask_routes_module = ModuleType("flask_routes")
    flask_routes_module.create_flask_app = MagicMock(return_value=(MagicMock(), MagicMock()))
    sys.modules["flask_routes"] = flask_routes_module


_STUBBED_MODULES = (
    "discord",
    "discord.ext",
    "discord.ext.commands",
    "yt_dlp",
    "dotenv",
    "aiohttp",
    "features.music.music_bot",
    "features.music.music_service",
    "features.tts.tts_handler",
    "flask_routes",
)

_saved_modules: dict[str, object | None] = {}


def _stash_module(name: str) -> None:
    if name not in _saved_modules:
        _saved_modules[name] = sys.modules.get(name)


def _reload_app(env: dict[str, str]):
    for key in list(sys.modules):
        if key == "app" or key.startswith("app."):
            del sys.modules[key]
    _install_app_stubs()
    with patch.dict("os.environ", env, clear=True):
        return importlib.import_module("app")


@pytest.fixture(autouse=True)
def _cleanup_app_import_stubs():
    yield
    for key in list(sys.modules):
        if key == "app" or key.startswith("app."):
            del sys.modules[key]
    for name, original in list(_saved_modules.items()):
        if original is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = original
        del _saved_modules[name]


@pytest.mark.unit
class TestAppOmnivoiceRegistration:
    def test_registers_omnivoice_sidecar_when_default_provider_is_elevenlabs(self):
        mock_client = MagicMock()
        env = {
            "DISCORD_BOT_TOKEN": "test-token",
            "TTS_PROVIDER": "elevenlabs",
            "ELEVEN_API_KEY": "test-eleven-key",
            "OMNIVOICE_API_URL": "http://localhost:5003",
        }
        with patch(
            "features.tts.http_tts.create_omnivoice_client", return_value=mock_client
        ) as factory:
            app_module = _reload_app(env)
        assert "omnivoice" in app_module.tts_providers
        assert app_module.tts_providers["omnivoice"] is mock_client
        factory.assert_called_once()

    def test_does_not_register_omnivoice_without_api_url(self):
        mock_factory = MagicMock()
        env = {
            "DISCORD_BOT_TOKEN": "test-token",
            "TTS_PROVIDER": "elevenlabs",
            "ELEVEN_API_KEY": "test-eleven-key",
        }
        with patch("features.tts.http_tts.create_omnivoice_client", mock_factory):
            app_module = _reload_app(env)
        assert "omnivoice" not in app_module.tts_providers
        mock_factory.assert_not_called()

    def test_omnivoice_primary_provider_does_not_double_register(self):
        mock_client = MagicMock()
        env = {
            "DISCORD_BOT_TOKEN": "test-token",
            "TTS_PROVIDER": "omnivoice",
            "OMNIVOICE_API_URL": "http://localhost:5003",
        }
        with patch(
            "features.tts.http_tts.create_omnivoice_client", return_value=mock_client
        ) as factory:
            app_module = _reload_app(env)
        assert "omnivoice" in app_module.tts_providers
        factory.assert_called_once()


@pytest.mark.unit
class TestAppWhisperProvider:
    def test_defaults_to_openai_api_when_key_set(self):
        app_module = _reload_app(
            {"DISCORD_BOT_TOKEN": "test-token", "OPENAI_API_KEY": "sk-test"}
        )
        assert app_module.music_bot.whisper_provider == "openai-api"
        assert app_module.music_bot.openai_api_key == "sk-test"

    def test_defaults_to_sidecar_without_key(self):
        app_module = _reload_app({"DISCORD_BOT_TOKEN": "test-token"})
        assert app_module.music_bot.whisper_provider == "sidecar"
        assert app_module.music_bot.openai_api_key is None

    def test_defaults_to_sidecar_when_key_blank(self):
        app_module = _reload_app(
            {"DISCORD_BOT_TOKEN": "test-token", "OPENAI_API_KEY": "   "}
        )
        assert app_module.music_bot.whisper_provider == "sidecar"
        assert app_module.music_bot.openai_api_key is None

    def test_explicit_provider_is_honored(self):
        app_module = _reload_app(
            {
                "DISCORD_BOT_TOKEN": "test-token",
                "WHISPER_PROVIDER": "zhipu",
                "OPENAI_API_KEY": "sk-test",
            }
        )
        assert app_module.music_bot.whisper_provider == "zhipu"

    def test_blank_whisper_provider_auto_selects_openai_api(self):
        app_module = _reload_app(
            {
                "DISCORD_BOT_TOKEN": "test-token",
                "WHISPER_PROVIDER": "   ",
                "OPENAI_API_KEY": "sk-test",
            }
        )
        assert app_module.music_bot.whisper_provider == "openai-api"


@pytest.mark.unit
class TestAppFlaskTtsProviders:
    def test_passes_tts_providers_into_flask_app(self):
        env = {
            "DISCORD_BOT_TOKEN": "test-token",
            "TTS_PROVIDER": "elevenlabs",
            "ELEVEN_API_KEY": "test-eleven-key",
            "OMNIVOICE_API_URL": "http://localhost:5003",
        }
        mock_client = MagicMock()
        with patch(
            "features.tts.http_tts.create_omnivoice_client", return_value=mock_client
        ):
            app_module = _reload_app(env)
        flask_routes = sys.modules["flask_routes"]
        flask_routes.create_flask_app.assert_called_once()
        kwargs = flask_routes.create_flask_app.call_args.kwargs
        assert kwargs["tts_providers"] is app_module.tts_providers
        assert kwargs["tts_providers"]["omnivoice"] is mock_client


@pytest.mark.unit
class TestAppPiperRegistration:
    def test_registers_piper_when_provider_is_piper(self):
        mock_client = MagicMock()
        env = {
            "DISCORD_BOT_TOKEN": "test-token",
            "TTS_PROVIDER": "piper",
        }
        with patch("features.tts.piper_tts.PiperTTS", return_value=mock_client) as factory:
            app_module = _reload_app(env)
        assert app_module.tts_providers["piper"] is mock_client
        factory.assert_called_once()
        flask_routes = sys.modules["flask_routes"]
        kwargs = flask_routes.create_flask_app.call_args.kwargs
        assert kwargs["tts_providers"]["piper"] is mock_client

    def test_does_not_register_piper_when_default_is_elevenlabs(self):
        env = {
            "DISCORD_BOT_TOKEN": "test-token",
            "TTS_PROVIDER": "elevenlabs",
            "ELEVEN_API_KEY": "test-eleven-key",
        }
        with patch("features.tts.piper_tts.PiperTTS") as factory:
            app_module = _reload_app(env)
        assert "piper" not in app_module.tts_providers
        factory.assert_not_called()

    def test_piper_init_failure_leaves_provider_unregistered(self):
        env = {
            "DISCORD_BOT_TOKEN": "test-token",
            "TTS_PROVIDER": "piper",
        }
        with patch(
            "features.tts.piper_tts.PiperTTS",
            side_effect=RuntimeError("piper missing"),
        ):
            app_module = _reload_app(env)
        assert "piper" not in app_module.tts_providers


@pytest.mark.unit
def test_run_discord_disables_duplicate_log_handler():
    app_module = _reload_app({"DISCORD_BOT_TOKEN": "test-token"})
    app_module.run_discord()
    app_module.bot.run.assert_called_once_with("test-token", log_handler=None)


@pytest.mark.unit
def test_bot_disables_everyone_and_role_mentions():
    app_module = _reload_app({"DISCORD_BOT_TOKEN": "test-token"})
    app_module.discord.AllowedMentions.assert_called_once_with(everyone=False, roles=False)
    kwargs = app_module.commands.Bot.call_args.kwargs
    assert kwargs["allowed_mentions"] is app_module.discord.AllowedMentions.return_value
