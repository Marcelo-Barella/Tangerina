import io
import logging
import struct
import wave
from collections import deque
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from features.tts.xai_tts import XAITTSClient, normalize_wav_header
from features.voice.dave import ReceiveStats
from features.voice.voice_commands import VoiceCommandSink

pytestmark = pytest.mark.unit

CHUNK = struct.pack("<hh", 20000, 10000) * 960


def _sink(transcript):
    sink = VoiceCommandSink(MagicMock(), MagicMock(), 1, None, "xai", MagicMock())
    sink._transcribe_audio = AsyncMock(return_value=transcript)
    sink._route_speech = AsyncMock()
    sink.audio_buffers[5] = deque([CHUNK] * 50)
    return sink


def _member():
    return SimpleNamespace(id=5, display_name="Ana")


def _wav():
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(24000)
        handle.writeframes(b"\x01\x00" * 2400)
    return buffer.getvalue()


def _with_sizes(audio, riff_size, data_size):
    patched = bytearray(audio)
    struct.pack_into("<I", patched, 4, riff_size)
    struct.pack_into("<I", patched, 40, data_size)
    return bytes(patched)


@pytest.mark.parametrize("transcript", [None, "", "   "])
async def test_empty_transcript_is_logged_with_stereo_duration(caplog, transcript):
    caplog.set_level(logging.INFO)
    sink = _sink(transcript)
    await sink.process_speech(_member())
    assert "STT clip metrics: duration=1.00s" in caplog.text
    assert "guild=1 Empty transcript from Ana: provider=xai duration=1.00s" in caplog.text
    sink._route_speech.assert_not_awaited()


async def test_empty_transcript_resets_end_chime():
    sink = _sink(None)
    sink.listening_mode[5] = True
    sink._play_chime = MagicMock()
    await sink.process_speech(_member())
    sink._play_chime.assert_called_once()
    assert 5 not in sink._end_chime_played


async def test_receive_stats_logged_even_when_gate_closed(caplog):
    sink = _sink("oi")
    stats = ReceiveStats()
    stats.record("decode_recovered")
    sink._voice_client._reader.receive_stats = stats
    sink._stt_accepting = False
    await sink.process_speech(_member())
    assert "decode_recovered=1" in caplog.text


def test_downmix_averages_channels():
    with wave.open(_sink(None)._combine_audio_chunks([CHUNK]), "rb") as handle:
        assert struct.unpack("<h", handle.readframes(1))[0] == 15000


@pytest.mark.parametrize("riff_size,data_size", [(0x80000023, 0x7FFFFFFF), (0xFFFFFFFF, 0xFFFFFFFF), (36, 0)])
def test_streamed_wav_header_is_repaired(tmp_path, riff_size, data_size):
    response = MagicMock(content=_with_sizes(_wav(), riff_size, data_size))
    with patch("features.tts.xai_tts.post_xai", return_value=response):
        path = XAITTSClient("key").generate_speech("oi", str(tmp_path / "a.wav"))
    assert (tmp_path / "a.wav").read_bytes() == _wav()
    with wave.open(path, "rb") as handle:
        assert handle.getnframes() == 2400


def test_valid_or_unknown_audio_is_untouched():
    for audio in (_wav(), b"ID3data", _wav()[:36]):
        assert normalize_wav_header(audio) is audio
