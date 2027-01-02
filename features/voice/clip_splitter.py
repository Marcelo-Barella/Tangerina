import audioop
import io
import wave
from typing import Awaitable, Callable, List, Optional

WINDOW_SEC = 0.02
SEARCH_SEC = 5.0
WAV_HEADER_BYTES = 44


def _encode(pcm: bytes, rate: int, width: int, channels: int) -> io.BytesIO:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(width)
        handle.setframerate(rate)
        handle.writeframes(pcm)
    buffer.seek(0)
    return buffer


def _quietest_cut(pcm: bytes, start: int, stop: int, window: int, width: int) -> int:
    offsets = range(start, stop - window + 1, window)
    return min(offsets, key=lambda offset: audioop.rms(pcm[offset:offset + window], width))


def split_wav(audio: io.BytesIO, max_sec: float) -> List[io.BytesIO]:
    audio.seek(0)
    with wave.open(audio, "rb") as handle:
        rate, width, channels = handle.getframerate(), handle.getsampwidth(), handle.getnchannels()
        frame_size = width * channels
        max_frames = int(max_sec * rate)
        if handle.getnframes() <= max_frames:
            audio.seek(0)
            return [audio]
        pcm = handle.readframes(handle.getnframes())
    limit = max_frames * frame_size
    window = int(WINDOW_SEC * rate) * frame_size
    search = min(int(SEARCH_SEC * rate) * frame_size, limit // 2)
    parts: List[io.BytesIO] = []
    offset = 0
    while len(pcm) - offset > limit:
        cut = _quietest_cut(pcm, offset + limit - search, offset + limit, window, width)
        parts.append(_encode(pcm[offset:cut], rate, width, channels))
        offset = cut
    parts.append(_encode(pcm[offset:], rate, width, channels))
    return parts


async def transcribe_in_parts(
    transcribe: Callable[[io.BytesIO, str], Awaitable[Optional[str]]],
    audio: io.BytesIO,
    prompt: str,
    max_sec: float,
    bytes_per_sec: int,
) -> Optional[str]:
    if audio.getbuffer().nbytes <= WAV_HEADER_BYTES + max_sec * bytes_per_sec:
        return await transcribe(audio, prompt)
    parts = split_wav(audio, max_sec)
    if len(parts) == 1:
        return await transcribe(audio, prompt)
    texts: List[str] = []
    for part in parts:
        text = await transcribe(part, prompt)
        if text is None:
            return None
        texts.append(text.strip())
    return " ".join(text for text in texts if text)
