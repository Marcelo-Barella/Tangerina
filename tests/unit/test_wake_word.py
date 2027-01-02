import json
import re
from collections import deque
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import requests

from features.voice.voice_commands import WHISPER_INITIAL_PROMPT, VoiceCommandSink
from features.voice.wake_word import command_after_wake_word
from features.voice.whisper_stt import filter_transcript
from features.voice.xai_stt import DEFAULT_XAI_STT_KEYTERMS, transcribe_xai

pytestmark = pytest.mark.unit

COMMON_PT_BR_WORDS = [
    "também", "então", "agora", "menina", "esquina", "piscina", "oficina", "rotina", "cortina",
    "gasolina", "gelatina", "margarina", "bailarina", "dançarina", "lamparina", "lanterna",
    "laranja", "laranjeira", "mexerica", "argentina", "angina", "angústia", "engenharia",
    "tangente", "tangência", "tanger", "tango", "tanque", "tanto", "tamanho", "tarde",
    "termina", "determina", "imagina", "cantina", "vitrine", "doutrina", "manjerona",
    "manjericão", "taverna", "carteira", "geladeira", "brincadeira", "atenderia", "atingiria",
    "manteria", "dançaria", "Angélica", "Carolina", "Catarina", "Marina", "Valentina",
    "Evangelina", "Regina", "Sabrina", "Cristina", "Londrina", "Itaperuna", "americana",
    "estrangeira", "temporada", "tranquila", "trabalha", "continua", "volume", "música",
]

COMMON_PT_BR_PHRASES = [
    "tem certeza", "tem menina", "tá menina", "tá marina", "da marina", "tão linda",
    "tanta gente", "tange o gado", "tanque cheio", "tem gente rindo", "tenta de novo",
    "tem cerveja", "tá cheirando", "tem farinha", "tá querendo", "dá pra ir na",
    "a gente ria", "tá na esquina", "tem angina", "dança menina", "toca a música",
    "para a música", "pula a música", "pausa a música", "continua a música", "sai daqui",
    "oi gente tudo bem", "bom dia pessoal", "vou jogar agora",
]


def _sink(provider="xai"):
    sink = VoiceCommandSink(MagicMock(), MagicMock(), 1, None, provider, MagicMock())
    sink._handle_voice_command = AsyncMock()
    sink._activate_listening_mode = AsyncMock()
    return sink


def _sent_fields():
    sent = []

    def send(request, **kwargs):
        sent.append(request)
        response = requests.Response()
        response.status_code, response._content = 200, json.dumps({"text": "Tangerina"}).encode()
        response.request, response.url = request, request.url
        return response

    with patch("requests.adapters.HTTPAdapter.send", side_effect=send):
        assert transcribe_xai(b"RIFFdata", "pt") == "Tangerina"
    assert sent[0].url == "https://api.x.ai/v1/stt"
    body = sent[0].body.decode("utf-8")
    return re.findall(r'name="([^"]+)"[^\r]*\r\n(?:[^\r]+\r\n)*\r\n(.*?)\r\n', body, re.DOTALL)


def _sent_keyterms():
    return [value for name, value in _sent_fields() if name == "keyterm"]


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in ("XAI_BASE_URL", "XAI_STT_MODEL", "XAI_STT_EXTRA_KEYTERMS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("XAI_API_KEY", "xai-fake-test-key")


class TestKeyterms:
    def test_defaults_sent_as_repeated_fields_before_file(self):
        fields = _sent_fields()
        assert [value for name, value in fields if name == "keyterm"] == list(DEFAULT_XAI_STT_KEYTERMS)
        assert fields[-1] == ("file", "RIFFdata")

    def test_defaults_are_supported_commands(self):
        wake_word, *commands = DEFAULT_XAI_STT_KEYTERMS
        supported = {keyword for keywords in VoiceCommandSink.VOICE_COMMANDS.values() for keyword in keywords}
        assert wake_word == "Tangerina"
        assert set(commands) <= supported | {"volume"}

    def test_extra_terms_from_env(self, monkeypatch):
        monkeypatch.setenv("XAI_STT_EXTRA_KEYTERMS", " Legião Urbana, ,Spotify,tangerina,spotify ")
        assert _sent_keyterms() == [*DEFAULT_XAI_STT_KEYTERMS, "Legião Urbana", "Spotify"]

    def test_blank_env_keeps_defaults(self, monkeypatch):
        monkeypatch.setenv("XAI_STT_EXTRA_KEYTERMS", "")
        assert _sent_keyterms() == list(DEFAULT_XAI_STT_KEYTERMS)

    def test_limits_are_enforced(self, monkeypatch):
        extras = ["x" * 51, "y" * 50] + [f"termo{index}" for index in range(150)]
        monkeypatch.setenv("XAI_STT_EXTRA_KEYTERMS", ",".join(extras))
        keyterms = _sent_keyterms()
        assert len(keyterms) == 100
        assert keyterms[0] == "Tangerina"
        assert keyterms[len(DEFAULT_XAI_STT_KEYTERMS)] == "y" * 50
        assert "x" * 51 not in keyterms


class TestMatching:
    @pytest.mark.parametrize("heard", [
        "Tangerina", "TANGERINA", "Tângerina", "Tangerína", "Ta\u0302ngerina", "Tanjerina",
        "Tangirina", "Tangerena", "Tangerinna", "Dangerina", "Tangerine",
        "Etangirina",
    ])
    def test_close_variants_match_anywhere(self, heard):
        assert command_after_wake_word(f"{heard}, toca música") == "toca música"
        assert command_after_wake_word(f"eu falei com {heard} pausa") == "pausa"

    @pytest.mark.parametrize("heard", [
        "Angelina", "Angélina", "Angerina", "Tantirina", "Tem cheirina",
        "da Angelina", "tá Angelina", "da Anjelina", "da Angelino", "da ange lina",
        "Daangelina", "Tangelina", "ange lina",
    ])
    def test_loose_variants_match_only_near_start(self, heard):
        assert command_after_wake_word(f"{heard}, pula") == "pula"
        assert command_after_wake_word(f"Oi, {heard}! pula") == "pula"
        assert command_after_wake_word(f"ontem eu vi {heard} no cinema") is None
        assert command_after_wake_word(f"vi {heard} ontem") is None

    @pytest.mark.parametrize("heard", ["tange rina", "Tange-rina", "tan gerina", "tan je rina", "tangi rina"])
    def test_split_words_are_stripped(self, heard):
        assert command_after_wake_word(f"{heard}: toca Legião Urbana") == "toca Legião Urbana"
        assert command_after_wake_word(f"agora {heard} volume 50") == "volume 50"

    @pytest.mark.parametrize("greeting", ["E aí", "eai", "I aí"])
    def test_loose_match_after_two_word_greeting(self, greeting):
        assert command_after_wake_word(f"{greeting}, Angelina, pula") == "pula"
        assert command_after_wake_word(f"{greeting}, vi Angelina") is None

    @pytest.mark.parametrize("heard", ["tangerinatoca", "Tângerinatoca", "Tangerina\u0301toca"])
    def test_glued_command_is_kept(self, heard):
        assert command_after_wake_word(f"{heard} música") == "toca música"

    def test_exact_match_wins_over_earlier_alias(self):
        assert command_after_wake_word("Angelina falou com Tangerina pausa") == "pausa"

    @pytest.mark.parametrize("text", ["Tangerina", "Tangerina.", "Tangerina?", "Tangerina!", "Tange rina..."])
    def test_bare_wake_word_has_empty_command(self, text):
        assert command_after_wake_word(text) == ""

    @pytest.mark.parametrize("samples", [COMMON_PT_BR_WORDS, COMMON_PT_BR_PHRASES, ["", "..."]])
    def test_common_words_do_not_trigger(self, samples):
        utterances = [
            template.format(sample)
            for sample in samples
            for template in ("{}", "{}, toca música", "oi {} pula", "eu acho que {} hoje")
        ]
        assert [text for text in utterances if command_after_wake_word(text) is not None] == []


class TestRouting:
    @pytest.mark.parametrize("text", ["Tangerina", "tangerina", "Tangerina.", "Tangerina?", " Tangerina! "])
    def test_filter_keeps_bare_wake_word(self, text):
        assert filter_transcript(text, WHISPER_INITIAL_PROMPT) == text.strip()

    @pytest.mark.parametrize("provider", ["xai", "openai-api", "openai", "sidecar", "zhipu"])
    async def test_all_providers_use_tolerant_matching(self, provider):
        sink = _sink(provider)
        member = MagicMock(id=7)
        sink.audio_buffers[7] = deque([b"\xff\x7f" * 1920] * 20)
        sink._transcribe_audio = AsyncMock(return_value="Tange rina?")
        await sink.process_speech(member)
        sink._activate_listening_mode.assert_awaited_once_with(member)
        sink._handle_voice_command.assert_not_awaited()

    async def test_command_excludes_matched_span(self):
        sink = _sink()
        member = MagicMock(id=7)
        await sink._route_speech(member, "Etangirina, toca música")
        sink._handle_voice_command.assert_awaited_once_with(member, "toca música")

    async def test_unmatched_text_is_passed_through(self):
        sink = _sink()
        member = MagicMock(id=7)
        await sink._route_speech(member, "vi a Angelina ontem")
        sink._handle_voice_command.assert_awaited_once_with(member, "vi a Angelina ontem")

    @pytest.mark.parametrize("text", ["toca a música da Angelina", "toca a música da Daangelina"])
    async def test_prefixed_alias_mid_utterance_keeps_command(self, text):
        sink = _sink()
        member = MagicMock(id=7)
        await sink._route_speech(member, text)
        sink._handle_voice_command.assert_awaited_once_with(member, text)
        sink._activate_listening_mode.assert_not_awaited()
