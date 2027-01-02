import logging
import struct
import threading
from collections import Counter
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)

OPUS_SILENCE = b"\xf8\xff\xfe"
DAVE_MAGIC_MARKER = b"\xfa\xfa"
DAVE_MIN_FRAME_BYTES = 11
PASSTHROUGH_EXPIRY_SEC = 10
SAMPLES_PER_FRAME = 960
WARNING_INTERVAL = 250
PROBLEM_COUNTERS = ("dave_failed", "dave_not_ready", "dave_unknown_user", "decode_recovered", "decode_failed")
COUNTER_NAMES = ("dave_decrypted", "dave_passthrough", *PROBLEM_COUNTERS, "gap_skipped")


def is_dave_frame(frame: bytes) -> bool:
    return len(frame) >= DAVE_MIN_FRAME_BYTES and frame.endswith(DAVE_MAGIC_MARKER)


def strip_rtp_padding(frame: bytes) -> bytes:
    if not frame:
        return frame
    padding = frame[-1]
    if padding == 0 or padding > len(frame):
        return frame
    return frame[:-padding]


class ReceiveStats:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._total: Counter = Counter()
        self._window: Counter = Counter()

    def record(self, name: str) -> int:
        with self._lock:
            self._total[name] += 1
            self._window[name] += 1
            return self._total[name]

    def record_problem(self, name: str, ssrc: Any, reason: str) -> None:
        total = self.record(name)
        if total == 1 or total % WARNING_INTERVAL == 0:
            logger.warning("Voice receive %s for ssrc %s (total=%d): %s", name, ssrc, total, reason)

    def take_window(self) -> Dict[str, int]:
        with self._lock:
            window = {name: self._window[name] for name in COUNTER_NAMES}
            self._window.clear()
        return window

    def log_window(self, guild_id: Any) -> None:
        window = self.take_window()
        if not any(window.values()):
            return
        level = logging.WARNING if any(window[name] for name in PROBLEM_COUNTERS) else logging.INFO
        summary = " ".join(f"{name}={count}" for name, count in window.items())
        logger.log(level, "guild=%s Voice receive stats: %s", guild_id, summary)


def receive_stats_for(voice_client: Any) -> Optional[ReceiveStats]:
    reader = getattr(voice_client, "_reader", None)
    stats = getattr(reader, "receive_stats", None)
    return stats if isinstance(stats, ReceiveStats) else None


def log_receive_stats(voice_client: Any, guild_id: Any) -> None:
    stats = receive_stats_for(voice_client)
    if stats is not None:
        stats.log_window(guild_id)


def _dave_state(voice_client: Any) -> Tuple[Any, int]:
    connection = getattr(voice_client, "_connection", None)
    return getattr(connection, "dave_session", None), getattr(connection, "dave_protocol_version", 0)


def _allows_plaintext(voice_client: Any, version: int) -> bool:
    return not version or bool(getattr(voice_client._connection, "dave_downgraded", False))


def _record_decrypted(stats: ReceiveStats, version: int) -> None:
    if stats.record("dave_decrypted") == 1:
        logger.info("DAVE decryption active on voice receive (protocol %s)", version)


def _decrypt_unmapped_frame(session: Any, version: int, ssrc: int, frame: bytes, stats: ReceiveStats) -> bytes:
    import davey

    for member_id in session.get_user_ids():
        try:
            plaintext = session.decrypt(member_id, davey.MediaType.audio, bytes(frame))
        except ValueError:
            continue
        _record_decrypted(stats, version)
        return plaintext
    stats.record_problem("dave_unknown_user", ssrc, "no user mapped to ssrc")
    return OPUS_SILENCE


def _accept_plaintext(frame: bytes, stats: ReceiveStats) -> bytes:
    stats.record("dave_passthrough")
    return frame


def decrypt_dave_frame(voice_client: Any, ssrc: int, frame: bytes, stats: ReceiveStats) -> bytes:
    if not frame:
        return OPUS_SILENCE
    if frame == OPUS_SILENCE:
        return frame
    session, version = _dave_state(voice_client)
    encrypted = is_dave_frame(frame)
    if session is None and not version and not encrypted:
        return frame
    if not encrypted and _allows_plaintext(voice_client, version):
        return _accept_plaintext(frame, stats)
    if session is None or not session.ready:
        stats.record_problem("dave_not_ready", ssrc, "DAVE session has no keys yet")
        return OPUS_SILENCE
    user_id = voice_client._get_id_from_ssrc(ssrc)
    if user_id is None:
        if encrypted:
            return _decrypt_unmapped_frame(session, version, ssrc, frame, stats)
        stats.record_problem("dave_unknown_user", ssrc, "no user mapped to ssrc")
        return OPUS_SILENCE
    import davey

    try:
        plaintext = session.decrypt(user_id, davey.MediaType.audio, bytes(frame))
    except ValueError as error:
        stats.record_problem("dave_failed", ssrc, str(error))
        return OPUS_SILENCE
    if not encrypted:
        return _accept_plaintext(plaintext, stats)
    _record_decrypted(stats, version)
    return plaintext


def wrap_decryptor_for_dave(reader: Any) -> None:
    decryptor = reader.decryptor
    transport_decrypt = decryptor.decrypt_rtp
    stats = ReceiveStats()
    reader.receive_stats = stats

    def decrypt_rtp(packet: Any) -> bytes:
        frame = transport_decrypt(packet)
        if getattr(packet, "padding", False):
            frame = strip_rtp_padding(frame)
        return decrypt_dave_frame(reader.voice_client, packet.ssrc, frame, stats)

    decryptor.decrypt_rtp = decrypt_rtp


def _connected_user_ids(state: Any) -> Set[int]:
    if not hasattr(state, "connected_user_ids"):
        state.connected_user_ids = set()
    return state.connected_user_ids


def _recognized_user_ids(state: Any) -> List[int]:
    return [*_connected_user_ids(state), state.user.id]


def _track_connected_users(websocket: Any, message: Dict[str, Any]) -> None:
    users = _connected_user_ids(websocket._connection)
    opcode = message["op"]
    if opcode == websocket.READY:
        users.clear()
    elif opcode == websocket.CLIENTS_CONNECT:
        users.update(int(user_id) for user_id in message["d"]["user_ids"])
    elif opcode == websocket.CLIENT_DISCONNECT:
        users.discard(int(message["d"]["user_id"]))


async def _receive_proposals(websocket: Any, message: bytes) -> None:
    import davey

    websocket.seq_ack = struct.unpack_from(">H", message, 0)[0]
    state = websocket._connection
    operation = davey.ProposalsOperationType.append if message[3] == 0 else davey.ProposalsOperationType.revoke
    try:
        result = state.dave_session.process_proposals(operation, message[4:], _recognized_user_ids(state))
    except ValueError as error:
        logger.warning("Rejected DAVE proposals: %s", error)
        return
    if result is not None:
        await websocket.send_binary(websocket.MLS_COMMIT_WELCOME, result.commit + (result.welcome or b""))


def _finish_upgrade(state: Any) -> None:
    state.dave_downgraded = False
    state.dave_session.set_passthrough_mode(False, PASSTHROUGH_EXPIRY_SEC)


async def _receive_group_change(websocket: Any, message: bytes) -> None:
    websocket.seq_ack, opcode, transition_id = struct.unpack_from(">HBH", message, 0)
    state = websocket._connection
    session = state.dave_session
    recognized = _recognized_user_ids(state)
    try:
        if opcode == websocket.MLS_WELCOME:
            session.process_welcome(message[5:], recognized)
        elif not session.process_commit(message[5:], recognized):
            logger.debug("Ignored DAVE commit for transition %s", transition_id)
            return
        session.prepare_transition(transition_id, session.protocol_version)
        if transition_id != 0:
            state.dave_pending_transitions[transition_id] = state.dave_protocol_version
            await websocket.send_transition_ready(transition_id)
        elif state.dave_downgraded:
            _finish_upgrade(state)
    except Exception as error:
        logger.warning("DAVE transition %s failed, resetting session: %s", transition_id, error)
        await state._recover_from_invalid_commit(transition_id)


async def _receive_prepare_transition(websocket: Any, message: Dict[str, Any]) -> None:
    websocket.seq_ack = message.get("seq", websocket.seq_ack)
    state = websocket._connection
    transition_id = message["d"]["transition_id"]
    version = message["d"]["protocol_version"]
    try:
        state.dave_session.prepare_transition(transition_id, version)
    except Exception as error:
        logger.warning("Failed to prepare DAVE transition %s, resetting session: %s", transition_id, error)
        await state._recover_from_invalid_commit(transition_id)
        await websocket._hook(websocket, message)
        return
    state.dave_pending_transitions[transition_id] = version
    if version == 0:
        state.dave_session.set_passthrough_mode(True)
    if transition_id == 0:
        await state._execute_transition(transition_id)
    else:
        await websocket.send_transition_ready(transition_id)
    await websocket._hook(websocket, message)


def _execute_session_transition(state: Any, transition_id: int) -> bool:
    try:
        if state.dave_session.execute_transition(transition_id):
            return True
        logger.warning("DAVE transition %s was not prepared", transition_id)
    except Exception as error:
        logger.warning("Failed to execute DAVE transition %s: %s", transition_id, error)
    state.dave_pending_transitions.pop(transition_id, None)
    return False


def _can_send_encrypted(connection: Any) -> bool:
    return connection.dave_protocol_version != 0 and connection.dave_session is not None and connection.dave_session.ready


def _patch_gateway(websocket_class: Any) -> None:
    original_binary = websocket_class.received_binary_message
    original_message = websocket_class.received_message
    group_opcodes = (websocket_class.MLS_ANNOUNCE_COMMIT_TRANSITION, websocket_class.MLS_WELCOME)

    async def received_binary_message(self: Any, message: bytes) -> None:
        if len(message) >= 5 and message[2] in group_opcodes and self._connection.dave_session is not None:
            await _receive_group_change(self, message)
            return
        if len(message) >= 4 and message[2] == self.MLS_PROPOSALS and self._connection.dave_session is not None:
            await _receive_proposals(self, message)
            return
        await original_binary(self, message)

    async def received_message(self: Any, message: Dict[str, Any]) -> None:
        state = self._connection
        _track_connected_users(self, message)
        if message["op"] == self.DAVE_PREPARE_TRANSITION and state.dave_session is not None:
            await _receive_prepare_transition(self, message)
            return
        if message["op"] == self.SESSION_DESCRIPTION:
            state.dave_downgraded = message["d"]["dave_protocol_version"] == 0
        await original_message(self, message)

    websocket_class.received_binary_message = received_binary_message
    websocket_class.received_message = received_message


def _patch_connection_state(state_class: Any) -> None:
    original_reinit = state_class.reinit_dave_session
    original_execute = state_class._execute_transition

    async def reinit_dave_session(self: Any) -> None:
        self.dave_pending_transitions.clear()
        await original_reinit(self)
        if self.dave_session is not None and (self.dave_downgraded or not self.dave_protocol_version):
            self.dave_session.set_passthrough_mode(True)

    async def _execute_transition(self: Any, transition_id: int) -> None:
        if self.dave_session is None or transition_id not in self.dave_pending_transitions:
            await original_execute(self, transition_id)
            return
        if transition_id != 0 and not _execute_session_transition(self, transition_id):
            return
        upgrading = self.dave_downgraded and self.dave_pending_transitions[transition_id] != 0
        await original_execute(self, transition_id)
        if upgrading:
            _finish_upgrade(self)

    def can_encrypt(self: Any) -> bool:
        return _can_send_encrypted(self) and not self.dave_downgraded

    state_class.reinit_dave_session = reinit_dave_session
    state_class._execute_transition = _execute_transition
    state_class.can_encrypt = property(can_encrypt)


def _patch_voice_client(client_class: Any) -> None:
    original_send = client_class.send_audio_packet

    def send_audio_packet(self: Any, data: bytes, *, encode: bool = True) -> None:
        connection = self._connection
        if connection.can_encrypt and not connection.dave_session.can_encrypt:
            self.checked_add("sequence", 1, 65535)
            self.checked_add("timestamp", SAMPLES_PER_FRAME, 4294967295)
            return
        original_send(self, data, encode=encode)

    client_class.send_audio_packet = send_audio_packet


def apply_dave_transition_patches() -> None:
    try:
        import davey
        from discord.gateway import DiscordVoiceWebSocket
        from discord.voice_client import VoiceClient
        from discord.voice_state import VoiceConnectionState
    except ImportError:
        return
    if not hasattr(davey.DaveSession, "prepare_transition"):
        return
    if getattr(VoiceConnectionState, "_tangerina_dave_patched", False):
        return
    _patch_gateway(DiscordVoiceWebSocket)
    _patch_connection_state(VoiceConnectionState)
    _patch_voice_client(VoiceClient)
    VoiceConnectionState._tangerina_dave_patched = True
