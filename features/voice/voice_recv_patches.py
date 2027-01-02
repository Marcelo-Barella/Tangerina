import logging
import time
from typing import Any, Callable, Tuple

from features.voice.dave import ReceiveStats, apply_dave_transition_patches, wrap_decryptor_for_dave

logger = logging.getLogger(__name__)
_patched = False
_crypto_patched = False

NOISY_LOG_PREFIXES = {
    "discord.ext.voice_recv.reader": ("Received unexpected rtcp packet: type=200,",),
    "discord.ext.voice_recv.gateway": ("WS payload has extra keys: {'seq':",),
}


class _NoiseFilter(logging.Filter):
    def __init__(self, prefixes: Tuple[str, ...]) -> None:
        super().__init__()
        self.prefixes = prefixes

    def filter(self, record: logging.LogRecord) -> bool:
        return not record.getMessage().startswith(self.prefixes)


def silence_voice_recv_noise() -> None:
    for name, prefixes in NOISY_LOG_PREFIXES.items():
        target = logging.getLogger(name)
        if not any(isinstance(existing, _NoiseFilter) for existing in target.filters):
            target.addFilter(_NoiseFilter(prefixes))


def _record_stat(decoder: Any, name: str, reason: str = "") -> None:
    reader = getattr(getattr(decoder, "router", None), "reader", None)
    stats = getattr(reader, "receive_stats", None)
    if not isinstance(stats, ReceiveStats):
        return
    if reason:
        stats.record_problem(name, getattr(decoder, "ssrc", "?"), reason)
        return
    stats.record(name)


def _skip_sequence_gap(decoder: Any, timeout: float) -> Any:
    buffer = decoder._buffer
    packet = buffer.pop(timeout=timeout)
    if packet is None:
        if not buffer:
            return None
        packet = buffer._pop()
        if buffer._last_tx_seq >= 0 and packet.sequence != (buffer._last_tx_seq + 1) % 65536:
            _record_stat(decoder, "gap_skipped")
        buffer._last_tx_seq = packet.sequence
        buffer._update_has_item()
        return packet
    if not packet:
        return decoder._make_fakepacket()
    return packet


def _decode_with_fec(decoder: Any, packet_data: bytes) -> bytes:
    return decoder.decode(packet_data, fec=True)


def _decode_plc(decoder: Any) -> bytes | None:
    try:
        return decoder.decode(None, fec=False)
    except Exception:
        return None


def _recover_opus_decode(decoder: Any, packet_data: bytes, exc: Exception, ssrc: Any) -> bytes:
    try:
        return _decode_with_fec(decoder, packet_data)
    except Exception:
        pcm = _decode_plc(decoder)
        if pcm:
            return pcm
        logger.warning("Opus decode failed for ssrc %s after FEC recovery", ssrc)
        raise exc


def _wrap_decryptor_for_crypto_resync(reader: Any) -> None:
    if getattr(reader.decryptor, "_tangerina_crypto_wrap", False):
        return
    try:
        from nacl.exceptions import CryptoError
    except ImportError:
        return

    decryptor = reader.decryptor

    def wrap(method_name: str) -> None:
        original = getattr(decryptor, method_name)

        def wrapped(*args: Any, **kwargs: Any) -> Any:
            try:
                return original(*args, **kwargs)
            except CryptoError:
                try:
                    decryptor.update_secret_key(bytes(reader.voice_client.secret_key))
                except Exception:
                    logger.warning(
                        "Failed to resync voice secret_key after CryptoError",
                        exc_info=True,
                    )
                try:
                    return original(*args, **kwargs)
                except CryptoError:
                    sink = getattr(reader, "sink", None)
                    if sink is not None and hasattr(sink, "note_crypto_error"):
                        sink.note_crypto_error()
                    raise

        wrapped._tangerina_crypto_wrap = True
        setattr(decryptor, method_name, wrapped)

    for name in ("decrypt_rtp", "decrypt_rtcp"):
        if hasattr(decryptor, name):
            wrap(name)
    decryptor._tangerina_crypto_wrap = True


def _patch_audio_reader_crypto_resync() -> None:
    global _crypto_patched
    if _crypto_patched:
        return
    try:
        from discord.ext.voice_recv.reader import AudioReader
    except ImportError:
        return
    if getattr(AudioReader, "_tangerina_reader_patched", False):
        _crypto_patched = True
        return

    original_init = AudioReader.__init__

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        original_init(self, *args, **kwargs)
        _wrap_decryptor_for_crypto_resync(self)
        wrap_decryptor_for_dave(self)

    AudioReader.__init__ = __init__
    AudioReader._tangerina_reader_patched = True
    _crypto_patched = True
    logger.info("Applied voice_recv CryptoError secret_key resync patch")


def apply_voice_recv_patches() -> None:
    global _patched
    apply_dave_transition_patches()
    silence_voice_recv_noise()
    if _patched:
        _patch_audio_reader_crypto_resync()
        return
    try:
        from discord.ext.voice_recv import opus as vr_opus
        from discord.opus import OpusError
    except ImportError:
        _patch_audio_reader_crypto_resync()
        return
    if getattr(vr_opus.PacketDecoder._decode_packet, "_tangerina_patched", False):
        _patched = True
        _patch_audio_reader_crypto_resync()
        return
    original_decode: Callable[..., Tuple[Any, bytes]] = vr_opus.PacketDecoder._decode_packet

    def _decode_packet_resilient(self: Any, packet: Any) -> Tuple[Any, bytes]:
        assert self._decoder is not None
        if not packet:
            try:
                return original_decode(self, packet)
            except OpusError as exc:
                plc = _decode_plc(self._decoder)
                _record_stat(self, "decode_recovered" if plc else "decode_failed", str(exc))
                return packet, plc or b""
        try:
            pcm = self._decoder.decode(packet.decrypted_data, fec=False)
            return packet, pcm
        except OpusError as exc:
            try:
                pcm = _recover_opus_decode(self._decoder, packet.decrypted_data, exc, getattr(self, "ssrc", "?"))
            except OpusError:
                _record_stat(self, "decode_failed", str(exc))
                raise
            _record_stat(self, "decode_recovered", str(exc))
            return packet, pcm

    _decode_packet_resilient._tangerina_patched = True
    vr_opus.PacketDecoder._decode_packet = _decode_packet_resilient
    vr_opus.PacketDecoder._get_next_packet = _skip_sequence_gap
    _patched = True
    logger.info("Applied voice_recv FEC resilience patch")
    _patch_audio_reader_crypto_resync()
