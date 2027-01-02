import audioop
import math
import struct
import threading
from typing import Any, Callable, Sequence

CHIME_SAMPLE_RATE = 48000
CHIME_SAMPLE_WIDTH = 2
CHIME_FREQUENCIES = (523.25, 659.25, 783.99)
CHIME_NOTE_MS = 120
CHIME_ATTACK_MS = 10
CHIME_RELEASE_MS = 40
CHIME_SUSTAIN_END = 0.6
CHIME_PEAK_DBFS = -14.0
CHIME_DURATION_SEC = len(CHIME_FREQUENCIES) * CHIME_NOTE_MS / 1000
CHIME_CAPTURE_GUARD_SEC = CHIME_DURATION_SEC + 0.2


def _samples_for(milliseconds: int) -> int:
    return CHIME_SAMPLE_RATE * milliseconds // 1000


def _raised_cosine(position: float) -> float:
    return 0.5 - 0.5 * math.cos(math.pi * min(position, 1.0))


def _envelope(index: int) -> float:
    note_samples = _samples_for(CHIME_NOTE_MS)
    attack_samples = _samples_for(CHIME_ATTACK_MS)
    release_samples = _samples_for(CHIME_RELEASE_MS)
    attack = _raised_cosine(index / attack_samples)
    release = _raised_cosine((note_samples - 1 - index) / release_samples)
    decay_progress = max(index - attack_samples, 0) / (note_samples - attack_samples)
    decay = 1.0 - (1.0 - CHIME_SUSTAIN_END) * decay_progress
    return attack * release * decay


def _generate_note(frequency: float) -> bytes:
    amplitude = 32767 * 10 ** (CHIME_PEAK_DBFS / 20)
    phase_step = 2 * math.pi * frequency / CHIME_SAMPLE_RATE
    samples = [
        int(amplitude * _envelope(index) * math.sin(phase_step * index))
        for index in range(_samples_for(CHIME_NOTE_MS))
    ]
    return b''.join(struct.pack('<hh', sample, sample) for sample in samples)


def generate_chime(frequencies: Sequence[float]) -> bytes:
    return b''.join(_generate_note(frequency) for frequency in frequencies)


RISING_CHIME = generate_chime(CHIME_FREQUENCIES)
FALLING_CHIME = generate_chime(tuple(reversed(CHIME_FREQUENCIES)))


class ChimeOverlay:
    def __init__(self, read_frame: Callable[[], bytes]) -> None:
        self._read_frame = read_frame
        self._pending = b''
        self._lock = threading.Lock()

    def start(self, chime: bytes) -> None:
        with self._lock:
            self._pending = chime

    def read(self) -> bytes:
        frame = self._read_frame()
        with self._lock:
            if not frame or not self._pending:
                return frame
            chime_frame = self._pending[:len(frame)].ljust(len(frame), b'\x00')
            self._pending = self._pending[len(frame):]
        return audioop.add(frame, chime_frame, CHIME_SAMPLE_WIDTH)


def play_chime(voice_client: Any, chime: bytes) -> bool:
    if not voice_client or not voice_client.is_connected() or not voice_client.is_playing():
        return False
    source = voice_client.source
    overlay = getattr(source, 'chime_overlay', None)
    if not isinstance(overlay, ChimeOverlay):
        overlay = ChimeOverlay(source.read)
        source.chime_overlay = overlay
        source.read = overlay.read
    overlay.start(chime)
    return True
