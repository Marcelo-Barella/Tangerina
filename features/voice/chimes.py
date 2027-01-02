import audioop
import math
import struct
import threading
from collections import Counter
from typing import Any, Callable, List, Optional, Sequence

CHIME_SAMPLE_RATE = 48000
CHIME_SAMPLE_WIDTH = 2
CHIME_FREQUENCIES = (523.25, 659.25, 783.99)
CHIME_NOTE_MS = 120
CHIME_ATTACK_MS = 10
CHIME_RELEASE_MS = 40
CHIME_SUSTAIN_END = 0.6
CHIME_PEAK_DBFS = -14.0
CHIME_DURATION_SEC = len(CHIME_FREQUENCIES) * CHIME_NOTE_MS / 1000
CHIME_CAPTURE_GUARD_SEC = CHIME_DURATION_SEC + 0.6
CHIME_FRAME_BYTES = 3840
ECHO_DECIMATION = 8
ECHO_MIN_RMS = 100
ECHO_TONE_RATIO = 0.25
ECHO_MIN_NOTE_FRAMES = 2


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


def _tone_ratio(samples: Sequence[int], frequency: float) -> float:
    coefficient = 2 * math.cos(2 * math.pi * frequency * ECHO_DECIMATION / CHIME_SAMPLE_RATE)
    previous, before_previous = 0.0, 0.0
    for sample in samples:
        previous, before_previous = sample + coefficient * previous - before_previous, previous
    power = previous ** 2 + before_previous ** 2 - coefficient * previous * before_previous
    energy = sum(sample * sample for sample in samples)
    return 2 * power / (len(samples) * energy)


def _chime_note(frame: bytes) -> Optional[float]:
    samples = struct.unpack(f'<{len(frame) // 2}h', frame)[::2 * ECHO_DECIMATION]
    ratio, frequency = max((_tone_ratio(samples, frequency), frequency) for frequency in CHIME_FREQUENCIES)
    return frequency if ratio >= ECHO_TONE_RATIO else None


def _is_chime_sequence(notes: List[float]) -> bool:
    sequence = [CHIME_FREQUENCIES.index(note) for note, count in Counter(notes).items() if count >= ECHO_MIN_NOTE_FRAMES]
    steps = {after - before for before, after in zip(sequence, sequence[1:])}
    return steps in ({1}, {-1})


def is_chime_echo(pcm: bytes) -> bool:
    frames = [pcm[start:start + CHIME_FRAME_BYTES] for start in range(0, len(pcm) - CHIME_FRAME_BYTES + 1, CHIME_FRAME_BYTES)]
    levels = [(frame, audioop.rms(frame, CHIME_SAMPLE_WIDTH)) for frame in frames]
    audible = [(_chime_note(frame), level ** 2) for frame, level in levels if level >= ECHO_MIN_RMS]
    chime_frames = [(note, energy) for note, energy in audible if note is not None]
    chime_energy = sum(energy for _, energy in chime_frames)
    total_energy = sum(energy for _, energy in audible)
    return chime_energy * 2 > total_energy and _is_chime_sequence([note for note, _ in chime_frames])
