import audioop
import math
import os
import threading
from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

CAPTURE_SAMPLE_RATE = 48000
CAPTURE_BYTES_PER_SEC = CAPTURE_SAMPLE_RATE * 4
FRAME_SEC = 0.02

ONSET_RMS = 300
HOLD_RMS = 150
NOISE_RATIO = 2.5
NOISE_BLOCK_FRAMES = 10
NOISE_WINDOW_BLOCKS = 15
PRE_ROLL_FRAMES = 15
TAIL_FRAMES = 10
MIN_VOICED_FRAMES = 5
UNMAPPED_FRAMES = 50
END_SILENCE_SEC = float(os.getenv("VOICE_END_SILENCE_SEC") or "0.7")
ROLLOVER_SEC = 60.0
ROLLOVER_SEARCH_SEC = 5.0
ROLLOVER_MAX_SILENCE_SEC = 0.1


def frame_level(pcm: bytes) -> int:
    if len(pcm) & 1:
        pcm = pcm[:-1]
    return audioop.rms(pcm, 2)


def quietest_index(levels: Sequence[int], start: int, stop: int) -> int:
    return min(range(start, stop), key=levels.__getitem__)


@dataclass
class Utterance:
    member: Any
    frames: List[bytes]
    levels: List[int]
    voiced_frames: int
    overlaps_chime: bool
    ended_at: Optional[float] = None

    def has_speech(self) -> bool:
        if self.voiced_frames < MIN_VOICED_FRAMES:
            return False
        active = [level for level in self.levels if level >= HOLD_RMS]
        return math.sqrt(sum(level * level for level in active) / len(active)) >= ONSET_RMS


class NoiseFloor:
    __slots__ = ("_blocks", "_block_min", "_block_count", "level")

    def __init__(self) -> None:
        self._blocks: Deque[int] = deque(maxlen=NOISE_WINDOW_BLOCKS)
        self._block_min = 32768
        self._block_count = 0
        self.level = 0

    def update(self, level: int) -> None:
        if level < self._block_min:
            self._block_min = level
        self._block_count += 1
        if self._block_count < NOISE_BLOCK_FRAMES:
            return
        self._blocks.append(self._block_min)
        self._block_min = 32768
        self._block_count = 0
        if len(self._blocks) == NOISE_WINDOW_BLOCKS:
            self.level = min(self._blocks)


class SpeakerCapture:
    def __init__(self, member: Any, frames: List[bytes]) -> None:
        self.member = member
        self.frames = frames
        self.levels: List[int] = []
        self.pre_roll: Deque[Tuple[bytes, int]] = deque(maxlen=PRE_ROLL_FRAMES)
        self.noise = NoiseFloor()
        self.active = False
        self.captured_bytes = 0
        self.voiced_frames = 0
        self.last_voiced_index = 0
        self.last_voiced_at = 0.0
        self.last_frame_at = 0.0
        self.overlaps_chime = False

    def push(self, pcm: bytes, now: float, overlaps_chime: bool) -> bool:
        level = frame_level(pcm)
        if now - self.last_frame_at >= END_SILENCE_SEC:
            self.pre_roll.clear()
            self.noise = NoiseFloor()
        self.last_frame_at = now
        self.noise.update(level)
        noise_gate = self.noise.level * NOISE_RATIO
        if self.active:
            self._append(pcm, level)
            if level >= max(HOLD_RMS, noise_gate):
                self._mark_voiced(now)
                self.overlaps_chime = self.overlaps_chime or overlaps_chime
            return False
        if level < max(ONSET_RMS, noise_gate):
            self.pre_roll.append((pcm, level))
            return False
        self.active = True
        self.overlaps_chime = overlaps_chime
        for held, held_level in self.pre_roll:
            self._append(held, held_level)
        self.pre_roll.clear()
        self._append(pcm, level)
        self._mark_voiced(now)
        return True

    def _append(self, pcm: bytes, level: int) -> None:
        self.frames.append(pcm)
        self.levels.append(level)
        self.captured_bytes += len(pcm)

    def _mark_voiced(self, now: float) -> None:
        self.voiced_frames += 1
        self.last_voiced_index = len(self.frames) - 1
        self.last_voiced_at = now

    def silence_for(self, now: float) -> float:
        return now - self.last_voiced_at

    def needs_rollover(self, now: float) -> bool:
        if self.captured_bytes < ROLLOVER_SEC * CAPTURE_BYTES_PER_SEC:
            return False
        return self.silence_for(now) < ROLLOVER_MAX_SILENCE_SEC

    def finish(self) -> Utterance:
        keep = self.last_voiced_index + 1 + TAIL_FRAMES
        utterance = Utterance(
            self.member, self.frames[:keep], self.levels[:keep],
            self.voiced_frames, self.overlaps_chime, self.last_voiced_at,
        )
        self.pre_roll.extend(zip(self.frames[keep:], self.levels[keep:]))
        self._reset([], [])
        self.active = False
        self.voiced_frames = 0
        self.overlaps_chime = False
        return utterance

    def roll_over(self) -> Utterance:
        stop = len(self.frames)
        start = max(1, stop - int(ROLLOVER_SEARCH_SEC / FRAME_SEC))
        cut = quietest_index(self.levels, start, stop)
        utterance = Utterance(
            self.member, self.frames[:cut], self.levels[:cut],
            self.voiced_frames, self.overlaps_chime, self.last_voiced_at,
        )
        self._reset(self.frames[cut:], self.levels[cut:])
        self.voiced_frames = sum(level >= HOLD_RMS for level in self.levels)
        self.last_voiced_index = len(self.frames) - 1
        self.overlaps_chime = False
        return utterance

    def _reset(self, frames: List[bytes], levels: List[int]) -> None:
        self.frames[:] = frames
        self.levels = levels
        self.captured_bytes = sum(map(len, frames))


class UtteranceCapture:
    def __init__(self, buffers: Dict[int, List[bytes]]) -> None:
        self._buffers = buffers
        self._speakers: Dict[int, SpeakerCapture] = {}
        self._unmapped: Dict[int, Deque[Tuple[bytes, float, bool]]] = {}
        self._lock = threading.Lock()

    def hold_unmapped(self, ssrc: int, pcm: bytes, now: float, overlaps_chime: bool) -> None:
        with self._lock:
            held = self._unmapped.get(ssrc)
            if held is None:
                held = self._unmapped[ssrc] = deque(maxlen=UNMAPPED_FRAMES)
            held.append((pcm, now, overlaps_chime))

    def push(self, member: Any, pcm: bytes, now: float, overlaps_chime: bool, ssrc: Optional[int]) -> Optional[SpeakerCapture]:
        with self._lock:
            speaker = self._speakers.get(member.id)
            if speaker is None:
                frames: List[bytes] = []
                self._buffers[member.id] = frames
                speaker = self._speakers[member.id] = SpeakerCapture(member, frames)
            started = False
            if self._unmapped:
                held_frames = self._unmapped.pop(ssrc, ())
                if held_frames and now - held_frames[-1][1] < END_SILENCE_SEC:
                    for held, held_at, held_overlaps_chime in held_frames:
                        started = speaker.push(held, held_at, held_overlaps_chime) or started
            started = speaker.push(pcm, now, overlaps_chime) or started
            return speaker if started else None

    def is_active(self, member_id: int) -> bool:
        speaker = self._speakers.get(member_id)
        return speaker is not None and speaker.active

    def poll(self, speaker: SpeakerCapture, now: float) -> Tuple[Optional[Utterance], float]:
        with self._lock:
            if not speaker.active or self._speakers.get(speaker.member.id) is not speaker:
                return None, 0.0
            remaining = END_SILENCE_SEC - speaker.silence_for(now)
            if remaining <= 0:
                return speaker.finish(), 0.0
            if speaker.needs_rollover(now):
                return speaker.roll_over(), remaining
            return None, remaining

    def take(self, member: Any) -> Optional[Utterance]:
        with self._lock:
            speaker = self._speakers.get(member.id)
            if speaker is not None and speaker.active:
                return speaker.finish()
            buffered = self._buffers.get(member.id)
            if not buffered:
                return None
            frames = list(buffered)
            buffered.clear()
            levels = [frame_level(frame) for frame in frames]
            voiced = sum(level >= HOLD_RMS for level in levels)
            return Utterance(member, frames, levels, voiced, False)

    def clear(self) -> None:
        with self._lock:
            self._speakers.clear()
            self._unmapped.clear()
            self._buffers.clear()
