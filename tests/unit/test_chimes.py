import asyncio
import audioop
import io
import math
import random
import struct
from collections import deque
from unittest.mock import AsyncMock, MagicMock, patch

import discord
import pytest

from features.voice.chimes import (
    CHIME_FREQUENCIES,
    CHIME_NOTE_MS,
    CHIME_SAMPLE_RATE,
    FALLING_CHIME,
    RISING_CHIME,
    generate_chime,
    is_chime_echo,
    play_chime,
)
from features.voice.voice_commands import VoiceCommandSink
from tests.conftest import TEST_GUILD_ID, TEST_USER_ID

pytestmark = pytest.mark.unit

FRAME_BYTES = 3840
NOTE_SAMPLES = CHIME_SAMPLE_RATE * CHIME_NOTE_MS // 1000
SPEECH_CHUNK = b'\xff\x7f' * 1920
NOISE_CHUNK = b''.join(struct.pack('<hh', value, value) for value in random.Random(0).choices(range(-8000, 8000), k=960))


def _left_channel(pcm: bytes) -> tuple:
    return struct.unpack(f'<{len(pcm) // 2}h', pcm)[::2]


def _notes(pcm: bytes) -> list:
    samples = _left_channel(pcm)
    return [samples[start:start + NOTE_SAMPLES] for start in range(0, len(samples), NOTE_SAMPLES)]


def _frequency(note: tuple) -> float:
    crossings = [index for index in range(1, len(note)) if note[index - 1] < 0 <= note[index]]
    return (len(crossings) - 1) * CHIME_SAMPLE_RATE / (crossings[-1] - crossings[0])


def _dbfs(pcm: bytes) -> float:
    peak = max(abs(sample) for sample in _left_channel(pcm))
    return 20 * math.log10(peak / 32768)


def _voice_client(music_sample: int = 0, frames: int = 40) -> MagicMock:
    music = struct.pack('<h', music_sample) * (FRAME_BYTES // 2 * frames)
    client = MagicMock()
    client.is_connected.return_value = True
    client.is_playing.return_value = True
    client.source = discord.PCMVolumeTransformer(discord.PCMAudio(io.BytesIO(music)), volume=0.5)
    return client


def _read_all(source: discord.AudioSource) -> bytes:
    return b''.join(iter(source.read, b''))


def _write_clip(sink: VoiceCommandSink, member: MagicMock, pcm: bytes) -> None:
    for start in range(0, len(pcm), FRAME_BYTES):
        sink.write(member, MagicMock(pcm=pcm[start:start + FRAME_BYTES]))


def _fill_speech(sink: VoiceCommandSink, chunk_count: int = 20) -> None:
    sink.audio_buffers[TEST_USER_ID] = deque([SPEECH_CHUNK] * chunk_count, maxlen=150)


@pytest.fixture
def member():
    return MagicMock(id=TEST_USER_ID, display_name='TestUser')


@pytest.fixture
def sink():
    client = _voice_client()
    music_service = MagicMock()
    music_service.music_bot.voice_clients = {TEST_GUILD_ID: client}
    music_service.set_volume = AsyncMock()
    chatbot = MagicMock(memory_manager=None)
    chatbot.generate_response = AsyncMock(return_value=None)
    instance = VoiceCommandSink(
        bot_instance=MagicMock(),
        voice_client=client,
        guild_id=TEST_GUILD_ID,
        zhipu_api_key=None,
        whisper_provider='sidecar',
        music_service=music_service,
        chatbot=chatbot,
        tts_providers={'piper': MagicMock()},
        speak_tts_func=AsyncMock(),
    )
    instance._health_monitor_started = True
    yield instance
    instance.cleanup()


class TestChimeGenerator:
    @pytest.mark.parametrize('chime', [RISING_CHIME, FALLING_CHIME])
    def test_length_fits_discord_frames(self, chime):
        duration_ms = len(chime) / (CHIME_SAMPLE_RATE * 4) * 1000
        assert 300 <= duration_ms <= 400
        assert len(chime) % FRAME_BYTES == 0
        assert len(_notes(chime)) == 3

    @pytest.mark.parametrize('chime', [RISING_CHIME, FALLING_CHIME])
    def test_peak_is_soft(self, chime):
        assert -20 <= _dbfs(chime) <= -12

    def test_channels_are_identical(self):
        samples = struct.unpack(f'<{len(RISING_CHIME) // 2}h', RISING_CHIME)
        assert samples[::2] == samples[1::2]

    def test_rising_chime_ascends(self):
        measured = [_frequency(note) for note in _notes(RISING_CHIME)]
        assert measured == sorted(measured)
        assert measured == pytest.approx(CHIME_FREQUENCIES, rel=0.02)

    def test_falling_chime_reverses_same_notes(self):
        measured = [_frequency(note) for note in _notes(FALLING_CHIME)]
        assert measured == sorted(measured, reverse=True)
        assert _notes(FALLING_CHIME) == _notes(RISING_CHIME)[::-1]

    def test_notes_ramp_in_and_out(self):
        edge = CHIME_SAMPLE_RATE // 1000
        for note in _notes(generate_chime(CHIME_FREQUENCIES)):
            peak = max(abs(sample) for sample in note)
            assert note[0] == 0
            assert note[-1] == 0
            assert max(abs(sample) for sample in note[:edge] + note[-edge:]) < peak * 0.1


class TestChimePlayback:
    def test_chime_mixes_over_music_at_full_level(self):
        client = _voice_client(music_sample=2000)
        source = client.source
        assert play_chime(client, RISING_CHIME) is True
        assert client.source is source
        output = _left_channel(_read_all(source))
        expected = tuple(1000 + sample for sample in _left_channel(RISING_CHIME))
        assert output[:len(expected)] == expected
        assert set(output[len(expected):]) == {1000}

    def test_mix_saturates_without_overflow(self):
        client = _voice_client(music_sample=32767)
        client.source.volume = 1.0
        play_chime(client, RISING_CHIME)
        assert max(_left_channel(_read_all(client.source))) == 32767

    def test_overlay_is_reused(self):
        client = _voice_client()
        play_chime(client, RISING_CHIME)
        overlay = client.source.chime_overlay
        play_chime(client, FALLING_CHIME)
        assert client.source.chime_overlay is overlay
        assert _read_all(client.source)[:len(FALLING_CHIME)] == FALLING_CHIME

    def test_skips_when_nothing_is_playing(self):
        client = _voice_client()
        client.is_playing.return_value = False
        assert play_chime(client, RISING_CHIME) is False
        assert play_chime(None, RISING_CHIME) is False
        assert not hasattr(client.source, 'chime_overlay')


class TestChimeEchoDetection:
    @pytest.mark.parametrize('chime', [RISING_CHIME, FALLING_CHIME])
    def test_detects_chime_echo(self, chime):
        assert is_chime_echo(bytes(FRAME_BYTES * 3) + chime) is True

    @pytest.mark.parametrize('chime', [RISING_CHIME, FALLING_CHIME])
    def test_detects_chime_echo_over_music(self, chime):
        music = audioop.mul(generate_chime((220.0, 330.0, 1100.0)), 2, 1.2)
        assert is_chime_echo(audioop.add(chime, music, 2)) is True

    def test_ignores_single_or_unordered_notes(self):
        assert is_chime_echo(generate_chime((523.25, 523.25, 523.25))) is False
        assert is_chime_echo(generate_chime((523.25, 783.99, 659.25))) is False

    def test_keeps_clip_dominated_by_louder_audio(self):
        quiet_chime = audioop.mul(RISING_CHIME, 2, 0.1)
        assert is_chime_echo(quiet_chime + NOISE_CHUNK * 6) is False

    def test_ignores_other_audio(self):
        assert is_chime_echo(NOISE_CHUNK * 20) is False
        assert is_chime_echo(generate_chime((440.0, 600.0, 900.0))) is False
        assert is_chime_echo(bytes(FRAME_BYTES * 10)) is False


class TestChimeTriggers:
    async def test_wake_word_plays_rising_chime_once(self, sink, member):
        _fill_speech(sink)
        sink._transcribe_audio = AsyncMock(return_value='Tangerina')
        with patch('features.voice.voice_commands.play_chime', wraps=play_chime) as played:
            await sink.process_speech(member)
        played.assert_called_once_with(sink._voice_client, RISING_CHIME)
        assert sink.listening_mode[TEST_USER_ID] is True
        assert _read_all(sink._voice_client.source)[:len(RISING_CHIME)] == RISING_CHIME

    async def test_no_chime_when_listening_cannot_start(self, sink, member):
        sink._get_current_volume = AsyncMock(return_value=None)
        with patch('features.voice.voice_commands.play_chime') as played:
            await sink._route_speech(member, 'Tangerina')
        played.assert_not_called()

    async def test_end_of_utterance_plays_falling_chime_once_before_processing(self, sink, member):
        await sink._route_speech(member, 'Tangerina')
        events = []
        sink._transcribe_audio = AsyncMock(side_effect=lambda *_: events.append('transcribe') or 'que horas sao')
        sink.chatbot.generate_response = AsyncMock(side_effect=lambda *_: events.append('reply'))
        _fill_speech(sink)
        with patch('features.voice.voice_commands.play_chime', side_effect=lambda _, chime: events.append(chime)):
            await sink.process_speech(member)
        assert events == [FALLING_CHIME, 'transcribe', 'reply']

    async def test_falling_chime_plays_once_per_listening_session(self, sink, member):
        await sink._route_speech(member, 'Tangerina')
        sink._transcribe_audio = AsyncMock(return_value='que horas sao')
        with patch('features.voice.voice_commands.play_chime') as played:
            _fill_speech(sink)
            first = asyncio.create_task(sink.process_speech(member))
            await asyncio.sleep(0)
            _fill_speech(sink)
            await asyncio.gather(first, sink.process_speech(member))
            played.assert_called_once_with(sink._voice_client, FALLING_CHIME)
            await sink._route_speech(member, 'Tangerina')
            _fill_speech(sink)
            await sink.process_speech(member)
        assert [call.args[1] for call in played.call_args_list] == [FALLING_CHIME, RISING_CHIME, FALLING_CHIME]

    @pytest.mark.parametrize('outcome', [None, RuntimeError('stt down')])
    async def test_falling_chime_rearms_after_failed_transcription(self, sink, member, outcome):
        await sink._route_speech(member, 'Tangerina')
        sink._transcribe_audio = AsyncMock(side_effect=[outcome, 'que horas sao'])
        with patch('features.voice.voice_commands.play_chime') as played:
            for _ in range(2):
                _fill_speech(sink)
                await sink.process_speech(member)
        assert [call.args[1] for call in played.call_args_list] == [FALLING_CHIME, FALLING_CHIME]

    async def test_no_falling_chime_outside_listening_or_for_noise(self, sink, member):
        sink._transcribe_audio = AsyncMock(return_value=None)
        with patch('features.voice.voice_commands.play_chime') as played:
            _fill_speech(sink)
            await sink.process_speech(member)
            sink.listening_mode[TEST_USER_ID] = True
            _fill_speech(sink, chunk_count=3)
            await sink.process_speech(member)
        played.assert_not_called()

    async def test_activation_plays_only_the_rising_chime(self, sink, member):
        await sink._route_speech(member, 'Tangerina')
        sink.speak_tts_func.assert_not_called()
        sink._voice_client.play.assert_not_called()
        output = _read_all(sink._voice_client.source)
        assert output[:len(RISING_CHIME)] == RISING_CHIME
        assert not any(output[len(RISING_CHIME):])

    async def test_chime_echo_is_not_processed_as_speech(self, sink, member):
        await sink._route_speech(member, 'Tangerina')
        sink._transcribe_audio = AsyncMock(return_value=None)
        _write_clip(sink, member, RISING_CHIME)
        with patch('features.voice.voice_commands.play_chime') as played:
            await sink.process_speech(member)
        sink._transcribe_audio.assert_not_called()
        played.assert_not_called()

    @pytest.mark.parametrize('chunks_before_chime', [0, 5])
    async def test_speech_during_chime_is_kept_intact(self, sink, member, chunks_before_chime):
        sink._transcribe_audio = AsyncMock(return_value=None)
        _write_clip(sink, member, NOISE_CHUNK * chunks_before_chime)
        await sink._route_speech(member, 'Tangerina')
        _write_clip(sink, member, NOISE_CHUNK * 20)
        assert list(sink.audio_buffers[TEST_USER_ID]) == [NOISE_CHUNK] * (chunks_before_chime + 20)
        await sink.process_speech(member)
        sink._transcribe_audio.assert_called_once()

    async def test_playback_failure_does_not_break_listening(self, sink, member):
        with patch('features.voice.voice_commands.play_chime', side_effect=RuntimeError('boom')):
            await sink._route_speech(member, 'Tangerina')
        assert sink.listening_mode[TEST_USER_ID] is True
        assert sink._chime_guard_until == 0.0
