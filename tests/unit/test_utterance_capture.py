import asyncio
import io
import logging
import struct
import time
import wave
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from features.voice import utterance_capture, voice_commands
from features.voice.chimes import RISING_CHIME
from features.voice.clip_splitter import split_wav, transcribe_in_parts
from features.voice.utterance_capture import (
    FRAME_SEC,
    MIN_VOICED_FRAMES,
    PRE_ROLL_FRAMES,
    TAIL_FRAMES,
    UNMAPPED_FRAMES,
    SpeakerCapture,
    UtteranceCapture,
    frame_level,
)
from features.voice.voice_commands import OPUS_SILENCE, VoiceCommandSink

pytestmark = pytest.mark.unit

FRAME_BYTES = 3840


def _frame(level):
    return struct.pack("<hhhh", level, level, -level, -level) * 480


SPEECH = _frame(3000)
ONSET = _frame(200)
QUIET = _frame(20)
SILENT = bytes(FRAME_BYTES)


def _speech(index):
    return SPEECH if index % 8 else _frame(400)


def _member(member_id=7):
    return SimpleNamespace(id=member_id, display_name="Ana")


def _data(pcm, ssrc=11, opus=b"opus"):
    return SimpleNamespace(pcm=pcm, packet=SimpleNamespace(ssrc=ssrc, decrypted_data=opus))


def _feed(speaker, frames, start=100.0, overlaps_chime=False):
    now = start
    started = False
    for frame in frames:
        started = speaker.push(frame, now, overlaps_chime) or started
        now += FRAME_SEC
    return started, now


def _sink(provider="sidecar"):
    sink = VoiceCommandSink(MagicMock(), MagicMock(), 1, "key", provider, MagicMock())
    sink._health_monitor_started = True
    sink._transcribe_audio = AsyncMock(return_value="Tangerina, toca Legião Urbana")
    sink._handle_voice_command = AsyncMock()
    return sink


def _live_sink(monkeypatch, provider="sidecar"):
    monkeypatch.setattr(utterance_capture, "END_SILENCE_SEC", 0.1)
    sink = _sink(provider)
    sink.music_bot_ref = SimpleNamespace(main_loop=asyncio.get_running_loop())
    return sink


async def _settle(sink):
    for _ in range(100):
        await asyncio.sleep(0.02)
        if not sink._is_mid_utterance(7):
            return
    raise AssertionError("utterance never finished")


def _wav_frames(buffer):
    buffer.seek(0)
    with wave.open(buffer, "rb") as handle:
        return handle.getnframes()


def test_frame_level_tolerates_odd_length():
    assert frame_level(SPEECH + b"\x01") == 3000


def test_long_utterance_keeps_every_frame_in_order():
    speaker = SpeakerCapture(_member(), [])
    frames = [_frame(1000 + index) if index % 8 else _frame(400) for index in range(1000)]
    started, _ = _feed(speaker, frames)
    assert started
    assert speaker.finish().frames == frames


def test_pre_roll_keeps_soft_onset():
    speaker = SpeakerCapture(_member(), [])
    _feed(speaker, [QUIET] * 30 + [ONSET] * 5 + [SPEECH] * 20)
    assert speaker.finish().frames == [QUIET] * (PRE_ROLL_FRAMES - 5) + [ONSET] * 5 + [SPEECH] * 20


def test_stale_pre_roll_is_discarded():
    speaker = SpeakerCapture(_member(), [])
    _, now = _feed(speaker, [ONSET] * 5)
    _feed(speaker, [SPEECH] * 20, start=now + 2)
    assert speaker.finish().frames == [SPEECH] * 20


def test_quiet_audio_never_starts():
    speaker = SpeakerCapture(_member(), [])
    started, _ = _feed(speaker, [ONSET] * 100)
    assert not started
    assert speaker.frames == []


def test_soft_syllables_hold_utterance_open():
    speaker = SpeakerCapture(_member(), [])
    _, now = _feed(speaker, [SPEECH] * 20 + [ONSET] * 20)
    assert speaker.silence_for(now) == pytest.approx(FRAME_SEC)


def test_tail_is_trimmed_and_reused_as_pre_roll():
    speaker = SpeakerCapture(_member(), [])
    _, now = _feed(speaker, [SPEECH] * 20 + [QUIET] * 40)
    assert speaker.finish().frames == [SPEECH] * 20 + [QUIET] * TAIL_FRAMES
    _feed(speaker, [SPEECH], start=now)
    assert speaker.frames == [QUIET] * PRE_ROLL_FRAMES + [SPEECH]


def test_steady_noise_stops_counting_as_speech():
    speaker = SpeakerCapture(_member(), [])
    noise = _frame(800)
    _, now = _feed(speaker, [noise] * 300)
    assert speaker.silence_for(now) > 2
    speaker.finish()
    started, now = _feed(speaker, [noise] * 100, start=now)
    assert not started
    started, _ = _feed(speaker, [_frame(6000)] * 10, start=now)
    assert started


def test_click_and_faint_audio_are_not_speech():
    speaker = SpeakerCapture(_member(), [])
    _, now = _feed(speaker, [SPEECH] * (MIN_VOICED_FRAMES - 1) + [QUIET] * 20)
    assert not speaker.finish().has_speech()
    _feed(speaker, [_frame(400)] + [ONSET] * 40, start=now + 2)
    assert not speaker.finish().has_speech()


def test_chime_overlap_is_tracked_per_utterance():
    speaker = SpeakerCapture(_member(), [])
    _, now = _feed(speaker, [SPEECH] * 10)
    _, now = _feed(speaker, [SPEECH] * 10, start=now, overlaps_chime=True)
    assert speaker.finish().overlaps_chime
    _feed(speaker, [SPEECH] * 10, start=now)
    assert not speaker.finish().overlaps_chime


def test_poll_waits_for_silence_then_finishes():
    capture = UtteranceCapture({})
    speaker = capture.push(_member(), SPEECH, 100.0, False, 11)
    assert capture.push(_member(), SPEECH, 100.02, False, 11) is None
    utterance, remaining = capture.poll(speaker, 100.22)
    assert utterance is None
    assert remaining == pytest.approx(utterance_capture.END_SILENCE_SEC - 0.2)
    utterance, remaining = capture.poll(speaker, 101.5)
    assert utterance.frames == [SPEECH, SPEECH]
    assert remaining == 0
    assert capture.poll(speaker, 102.0) == (None, 0.0)


def test_clear_invalidates_active_capture():
    buffers = {}
    capture = UtteranceCapture(buffers)
    speaker = capture.push(_member(), SPEECH, 100.0, False, 11)
    capture.clear()
    assert buffers == {}
    assert not capture.is_active(7)
    assert capture.poll(speaker, 200.0) == (None, 0.0)


def test_rollover_splits_at_quietest_frame_without_loss(monkeypatch):
    monkeypatch.setattr(utterance_capture, "ROLLOVER_SEC", 2.0)
    monkeypatch.setattr(utterance_capture, "ROLLOVER_SEARCH_SEC", 1.0)
    capture = UtteranceCapture({})
    frames = [_speech(index) for index in range(100)]
    frames[80] = _frame(200)
    speaker = capture.push(_member(), frames[0], 100.0, False, 11)
    for index, frame in enumerate(frames[1:], 1):
        capture.push(_member(), frame, 100.0 + index * FRAME_SEC, False, 11)
    first, remaining = capture.poll(speaker, 102.0)
    assert remaining > 0
    assert first.frames == frames[:80]
    assert capture.take(_member()).frames == frames[80:]


def test_rollover_waits_while_speaker_may_have_stopped(monkeypatch):
    monkeypatch.setattr(utterance_capture, "ROLLOVER_SEC", 1.0)
    capture = UtteranceCapture({})
    speaker = capture.push(_member(), _speech(0), 100.0, False, 11)
    for index in range(1, 60):
        capture.push(_member(), _speech(index), 100.0 + index * FRAME_SEC, False, 11)
    utterance, remaining = capture.poll(speaker, 101.5)
    assert utterance is None and remaining > 0
    utterance, _ = capture.poll(speaker, 102.0)
    assert len(utterance.frames) == 60


def test_unmapped_frames_are_replayed_for_their_ssrc():
    capture = UtteranceCapture({})
    for index in range(UNMAPPED_FRAMES + 5):
        capture.hold_unmapped(11, SPEECH, 100.0 + index * FRAME_SEC, False)
    capture.hold_unmapped(12, SPEECH, 101.0, False)
    speaker = capture.push(_member(), SPEECH, 101.1, False, 11)
    assert len(speaker.frames) == UNMAPPED_FRAMES + 1
    assert capture.push(_member(8), QUIET, 101.1, False, 13) is None


def test_stale_unmapped_frames_are_discarded():
    capture = UtteranceCapture({})
    capture.hold_unmapped(11, SPEECH, 100.0, False)
    assert capture.push(_member(), QUIET, 110.0, False, 11) is None


@pytest.mark.parametrize("held_during_chime", [True, False])
def test_unmapped_frames_keep_their_own_chime_state(held_during_chime):
    sink = _sink()
    sink._chime_guard_until = float("inf") if held_during_chime else 0.0
    sink.write(None, _data(SPEECH))
    sink._chime_guard_until = 0.0 if held_during_chime else float("inf")
    sink.write(_member(), _data(QUIET))
    assert sink._capture.take(_member()).overlaps_chime is held_during_chime


def test_sink_ignores_unusable_unmapped_frames():
    sink = _sink()
    sink.write(None, _data(SPEECH, opus=OPUS_SILENCE))
    sink.write(None, _data(b""))
    sink.write(None, SimpleNamespace(pcm=SPEECH))
    sink.write(_member(), _data(SPEECH))
    assert sink.audio_buffers[7] == [SPEECH]


def test_sink_recovers_frames_sent_before_mapping():
    sink = _sink()
    sink.write(None, _data(SPEECH))
    sink.write(_member(), _data(SPEECH))
    assert sink.audio_buffers[7] == [SPEECH, SPEECH]


@pytest.mark.parametrize("provider", ["xai", "sidecar", "openai-api", "openai", "zhipu"])
async def test_long_command_reaches_provider_whole(monkeypatch, provider):
    sink = _live_sink(monkeypatch, provider)
    for index in range(500):
        sink.write(_member(), _data(_speech(index)))
    await _settle(sink)
    sink._transcribe_audio.assert_awaited_once()
    assert _wav_frames(sink._transcribe_audio.await_args.args[0]) == 500 * 960
    sink._handle_voice_command.assert_awaited_once()
    assert sink._handle_voice_command.await_args.args[1] == "toca Legião Urbana"


async def test_pause_shorter_than_end_silence_stays_one_utterance(monkeypatch):
    sink = _live_sink(monkeypatch)
    monkeypatch.setattr(utterance_capture, "END_SILENCE_SEC", 0.4)
    for _ in range(20):
        sink.write(_member(), _data(SPEECH))
    await asyncio.sleep(0.1)
    for _ in range(20):
        sink.write(_member(), _data(SPEECH))
    await _settle(sink)
    sink._transcribe_audio.assert_awaited_once()
    assert _wav_frames(sink._transcribe_audio.await_args.args[0]) == 40 * 960


async def test_rollover_delivers_both_parts(monkeypatch):
    sink = _live_sink(monkeypatch)
    monkeypatch.setattr(utterance_capture, "ROLLOVER_SEC", 1.0)
    monkeypatch.setattr(utterance_capture, "ROLLOVER_SEARCH_SEC", 0.5)
    for index in range(60):
        sink.write(_member(), _data(_speech(index)))
    await _settle(sink)
    delivered = [_wav_frames(call.args[0]) for call in sink._transcribe_audio.await_args_list]
    assert len(delivered) == 2
    assert sum(delivered) == 60 * 960


async def test_gated_utterance_is_dropped(monkeypatch):
    sink = _live_sink(monkeypatch)
    sink._stt_accepting = False
    for _ in range(20):
        sink.write(_member(), _data(SPEECH))
    await _settle(sink)
    sink._transcribe_audio.assert_not_awaited()
    assert sink.audio_buffers[7] == []


async def test_speech_that_ended_inside_join_gate_is_dropped(monkeypatch):
    sink = _live_sink(monkeypatch)
    for _ in range(20):
        sink.write(_member(), _data(SPEECH))
    sink._post_join_ignore_until = time.monotonic() + 0.05
    await _settle(sink)
    sink._transcribe_audio.assert_not_awaited()
    for _ in range(20):
        sink.write(_member(), _data(SPEECH))
    await _settle(sink)
    sink._transcribe_audio.assert_awaited_once()


async def test_cleared_capture_ends_watch(monkeypatch):
    sink = _live_sink(monkeypatch)
    sink.write(_member(), _data(SPEECH))
    sink.begin_post_join_stt_gate()
    await asyncio.sleep(0.05)
    sink._transcribe_audio.assert_not_awaited()


async def test_chime_echo_is_still_rejected(monkeypatch):
    sink = _live_sink(monkeypatch)
    sink._chime_guard_until = float("inf")
    for start in range(0, len(RISING_CHIME), FRAME_BYTES):
        sink.write(_member(), _data(RISING_CHIME[start:start + FRAME_BYTES]))
    await _settle(sink)
    sink._transcribe_audio.assert_not_awaited()


def test_missing_loop_is_logged(caplog):
    sink = _sink()
    sink.music_bot_ref = SimpleNamespace(main_loop=None)
    sink.bot = SimpleNamespace(loop=None)
    sink.write(_member(), _data(SPEECH))
    assert "No running event loop available to process speech" in caplog.text
    assert sink.audio_buffers[7] == []


async def test_delivery_error_is_logged(monkeypatch, caplog):
    sink = _live_sink(monkeypatch)
    sink.process_speech = AsyncMock(side_effect=RuntimeError("boom"))
    sink.write(_member(), _data(SPEECH))
    await _settle(sink)
    assert "Error delivering utterance for user 7: boom" in caplog.text


async def test_listening_mode_outlasts_timeout_while_speaking(monkeypatch):
    sink = _live_sink(monkeypatch)
    monkeypatch.setattr(voice_commands, "LISTENING_DURATION", 0.05)
    monkeypatch.setattr(voice_commands, "LISTENING_BUSY_POLL_SEC", 0.01)
    monkeypatch.setattr(utterance_capture, "END_SILENCE_SEC", 0.3)
    sink._get_current_volume = AsyncMock(return_value=50)
    sink.music_service.set_volume = AsyncMock()
    sink._play_chime = MagicMock()
    sink.chatbot = MagicMock(memory_manager=None)
    sink.chatbot.generate_response = AsyncMock(return_value=None)
    sink._transcribe_audio = AsyncMock(return_value="que horas são")
    await sink._activate_listening_mode(_member())
    for _ in range(20):
        sink.write(_member(), _data(SPEECH))
    await asyncio.sleep(0.15)
    assert sink.listening_mode[7] is True
    await _settle(sink)
    sink.chatbot.generate_response.assert_awaited_once_with("que horas são")
    assert sink.listening_mode[7] is False


async def test_listening_mode_still_expires_when_idle(monkeypatch):
    sink = _sink()
    monkeypatch.setattr(voice_commands, "LISTENING_DURATION", 0.01)
    sink._get_current_volume = AsyncMock(return_value=50)
    sink.music_service.set_volume = AsyncMock()
    sink._play_chime = MagicMock()
    await sink._activate_listening_mode(_member())
    await asyncio.sleep(0.1)
    assert sink.listening_mode[7] is False


def _long_clip(seconds, quiet_at):
    frames = [SPEECH] * (seconds * 50)
    frames[int(quiet_at * 50)] = SILENT
    return _sink()._combine_audio_chunks(frames)


def test_split_wav_cuts_at_quietest_point():
    parts = split_wav(_long_clip(8, 4), 5.0)
    assert [_wav_frames(part) for part in parts] == [4 * 48000, 4 * 48000]


def test_split_wav_leaves_short_clip_alone():
    clip = _long_clip(2, 1)
    assert split_wav(clip, 5.0) == [clip]
    assert clip.tell() == 0


async def test_transcribe_in_parts_joins_text():
    transcribe = AsyncMock(side_effect=["Tangerina,", "", "toca"])
    text = await transcribe_in_parts(transcribe, _long_clip(11, 4), "p", 5.0, 96000)
    assert text == "Tangerina, toca"


async def test_transcribe_in_parts_passes_through_single_clip():
    transcribe = AsyncMock(return_value="oi")
    clip = _long_clip(2, 1)
    assert await transcribe_in_parts(transcribe, clip, "p", 5.0, 1) == "oi"
    transcribe.assert_awaited_once_with(clip, "p")
    assert await transcribe_in_parts(AsyncMock(return_value=""), _long_clip(8, 4), "p", 5.0, 96000) == ""


async def test_transcribe_in_parts_fails_when_a_part_fails():
    transcribe = AsyncMock(side_effect=["Tangerina,", None, "toca"])
    assert await transcribe_in_parts(transcribe, _long_clip(11, 4), "p", 5.0, 96000) is None
    assert transcribe.await_count == 2


async def test_zhipu_distinguishes_empty_text_from_failure(monkeypatch):
    response = MagicMock(status=200, json=AsyncMock(return_value={"text": ""}))
    session = MagicMock()
    session.__aenter__.return_value.post = MagicMock()
    session.__aenter__.return_value.post.return_value.__aenter__.return_value = response
    monkeypatch.setattr(voice_commands.aiohttp, "ClientSession", MagicMock(return_value=session))
    sink = _sink("zhipu")
    assert await sink._transcribe_zhipu_clip(io.BytesIO(b"short"), "") == ""
    assert await sink._transcribe_zhipu(io.BytesIO(b"short"), "") is None


async def test_zhipu_respects_thirty_second_limit():
    sink = _sink("zhipu")
    sink._transcribe_zhipu_clip = AsyncMock(return_value="parte")
    assert await sink._transcribe_zhipu(_long_clip(40, 28), "") == "parte parte"
    assert all(_wav_frames(call.args[0]) <= 30 * 48000 for call in sink._transcribe_zhipu_clip.await_args_list)
    sink._transcribe_zhipu_clip.reset_mock()
    await sink._transcribe_zhipu(io.BytesIO(b"short"), "")
    sink._transcribe_zhipu_clip.assert_awaited_once()


async def test_captured_utterance_keeps_voice_perf_logging(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="voice_perf")
    monkeypatch.setattr(voice_commands, "GLM_ASR_MAX_CLIP_SEC", 8.0)
    sink = _live_sink(monkeypatch, "zhipu")
    del sink._transcribe_audio
    sink._transcribe_zhipu_clip = AsyncMock(side_effect=["Tangerina,", "toca Legião Urbana"])
    for index in range(500):
        sink.write(_member(), _data(_speech(index)))
    await _settle(sink)
    stt, wake = [
        dict(pair.split("=", 1) for pair in record.getMessage().split()[1:])
        for record in caplog.records if record.name == "voice_perf"
    ]
    assert (stt["stage"], stt["provider"], stt["audio_in_ms"], stt["ok"]) == ("stt", "zhipu", "10000", "true")
    assert stt["text_len"] == str(len("Tangerina, toca Legião Urbana"))
    assert wake["stage"] == "wake"
    assert wake["utterance_id"] == stt["utterance_id"]
