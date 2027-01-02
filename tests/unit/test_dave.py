import asyncio
import logging
import struct
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import davey
import nacl.secret
import pytest
from discord.ext.voice_recv import BasicSink, rtp
from discord.ext.voice_recv.reader import AudioReader, PacketDecryptor
from discord.gateway import DiscordVoiceWebSocket
from discord.opus import OpusError
from discord.voice_client import VoiceClient
from discord.voice_state import VoiceConnectionState

from features.voice import dave, voice_recv_patches

pytestmark = pytest.mark.unit

BOT_ID = 1001
USER_ID = 2002
CHANNEL_ID = 3003
SSRC = 77
KEY = bytes(range(32))
MODE = "aead_xchacha20_poly1305_rtpsize"
FRAME = b"\x78" + bytes(range(60))
SEALED = b"\x11" * 60 + dave.DAVE_MAGIC_MARKER


@pytest.fixture(autouse=True)
def _patched():
    voice_recv_patches.apply_voice_recv_patches()


def _vector(data):
    size = len(data)
    return (bytes([size]) if size < 64 else struct.pack(">H", 0x4000 | size)) + data


class ExternalSender:
    def __init__(self):
        ec = pytest.importorskip("cryptography.hazmat.primitives.asymmetric.ec")
        self._ec = ec
        from cryptography.hazmat.primitives import hashes, serialization

        self._hash = hashes.SHA256()
        self._key = ec.generate_private_key(ec.SECP256R1())
        public = self._key.public_key().public_bytes(
            serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint
        )
        self.package = _vector(public) + b"\x00\x01\x01\x00"

    def add_proposal(self, key_package):
        content = (
            _vector(CHANNEL_ID.to_bytes(8, "big"))
            + struct.pack(">QBI", 0, 2, 0)
            + b"\x00\x02\x00\x01"
            + key_package
        )
        signed = b"\x00\x01\x00\x01" + content
        signature = self._key.sign(
            _vector(b"MLS 1.0 FramedContentTBS") + _vector(signed), self._ec.ECDSA(self._hash)
        )
        return _vector(signed + _vector(signature))


def _binary(opcode, payload, transition_id=None):
    header = struct.pack(">HB", 9, opcode)
    if transition_id is not None:
        header += struct.pack(">H", transition_id)
    return header + payload


async def _gateway(version=1, members=(USER_ID,)):
    client = SimpleNamespace(user=SimpleNamespace(id=BOT_ID), channel=SimpleNamespace(id=CHANNEL_ID))
    state = VoiceConnectionState.__new__(VoiceConnectionState)
    state.voice_client = client
    state.dave_session = None
    state.dave_protocol_version = 0
    state.dave_pending_transitions = {}
    state.dave_downgraded = False
    state.ssrc = 5
    websocket = DiscordVoiceWebSocket(MagicMock(), asyncio.get_running_loop(), hook=AsyncMock())
    websocket._connection = state
    websocket.send_as_json = AsyncMock()
    websocket.send_binary = AsyncMock()
    client.ws = websocket
    await websocket.received_message(
        {"op": 4, "d": {"mode": MODE, "secret_key": list(KEY), "dave_protocol_version": version}}
    )
    await websocket.received_message({"op": 11, "d": {"user_ids": [str(member) for member in members]}})
    return websocket, state


async def _welcome_bot(transition_id, members=(USER_ID,)):
    websocket, state = await _gateway(members=members)
    sender = ExternalSender()
    await websocket.received_binary_message(_binary(25, sender.package))
    key_package = websocket.send_binary.await_args.args[1]
    peer = davey.DaveSession(1, USER_ID, CHANNEL_ID)
    peer.set_external_sender(sender.package)
    peer.get_serialized_key_package()
    change = peer.process_proposals(davey.ProposalsOperationType.append, sender.add_proposal(key_package))
    peer.process_commit(change.commit)
    peer.prepare_transition(0, 1)
    await websocket.received_binary_message(_binary(30, change.welcome, transition_id))
    return websocket, state, peer


def _client(session, version=1, user_id=USER_ID):
    return SimpleNamespace(
        mode=MODE,
        dispatch_sink=MagicMock(),
        secret_key=list(KEY),
        _connection=SimpleNamespace(dave_session=session, dave_protocol_version=version),
        _ssrc_to_id={SSRC: user_id} if user_id else {},
        _get_id_from_ssrc=lambda ssrc: user_id,
        guild=SimpleNamespace(get_member=lambda member_id: SimpleNamespace(id=member_id)),
        client=SimpleNamespace(get_user=lambda member_id: None),
    )


def _wire(payload, sequence=1, padding=0):
    header = struct.pack(">BBHII", 0x80 | (0x20 if padding else 0), 0x78, sequence, sequence * 960, SSRC)
    body = payload + (bytes(padding - 1) + bytes([padding]) if padding else b"")
    nonce = struct.pack(">I", sequence) + bytes(20)
    return header + nacl.secret.Aead(KEY).encrypt(body, header, nonce).ciphertext + nonce[:4]


def _reader(client):
    reader = AudioReader(BasicSink(lambda user, data: None, decode=False), client)
    client._reader = reader
    return reader


def _session(**overrides):
    values = {"ready": True, "can_encrypt": True, "protocol_version": 1}
    values.update(overrides)
    session = MagicMock(**values)
    session.decrypt.return_value = FRAME
    session.get_user_ids.return_value = []
    return session


class TestTransitions:
    @pytest.mark.parametrize("transition_id", [0, 7])
    async def test_welcome_installs_keys_and_decrypts_through_reader(self, transition_id, caplog):
        caplog.set_level(logging.INFO)
        websocket, state, peer = await _welcome_bot(transition_id)
        assert state.dave_session.ready
        assert websocket.seq_ack == 9
        if transition_id:
            assert not state.dave_session.can_encrypt
            websocket.send_as_json.assert_awaited_with({"op": 23, "d": {"transition_id": transition_id}})
            await websocket.received_message({"op": 22, "d": {"transition_id": transition_id}})
        assert state.can_encrypt and state.dave_session.can_encrypt

        client = _client(state.dave_session)
        reader = _reader(client)
        reader.callback(_wire(peer.encrypt_opus(FRAME), 1, padding=6))
        reader.callback(_wire(peer.encrypt_opus(FRAME), 2))
        data = reader.packet_router.decoders[SSRC].pop_data()
        assert data.opus == FRAME
        assert data.source.id == USER_ID
        assert "DAVE decryption active" in caplog.text
        dave.log_receive_stats(client, 1)
        assert "dave_decrypted=2" in caplog.text
        assert peer.decrypt(BOT_ID, davey.MediaType.audio, state.dave_session.encrypt_opus(FRAME)) == FRAME

    async def test_frame_before_ssrc_mapping_is_decrypted(self):
        _, state, peer = await _welcome_bot(0)
        stats = dave.ReceiveStats()
        client = _client(state.dave_session, user_id=None)
        assert dave.decrypt_dave_frame(client, SSRC, peer.encrypt_opus(FRAME), stats) == FRAME
        assert stats.take_window()["dave_decrypted"] == 1

    async def test_welcome_with_unannounced_member_is_rejected(self):
        websocket, state, _ = await _welcome_bot(3, members=())
        websocket.send_as_json.assert_awaited_with({"op": 31, "d": {"transition_id": 3}})
        assert not state.dave_session.ready

    async def test_proposals_are_checked_against_roster(self, caplog):
        websocket, state = await _gateway()
        sender = ExternalSender()
        await websocket.received_binary_message(_binary(25, sender.package))
        peer = davey.DaveSession(1, USER_ID, CHANNEL_ID)
        peer.set_external_sender(sender.package)
        message = _binary(27, b"\x00" + sender.add_proposal(peer.get_serialized_key_package()))
        await websocket.received_message({"op": 13, "d": {"user_id": str(USER_ID)}})
        websocket.send_binary.reset_mock()
        await websocket.received_binary_message(message)
        websocket.send_binary.assert_not_awaited()
        assert "Rejected DAVE proposals" in caplog.text
        await websocket.received_message({"op": 11, "d": {"user_ids": [str(USER_ID)]}})
        await websocket.received_binary_message(message)
        assert websocket.send_binary.await_args.args[0] == 28
        websocket.initial_connection = AsyncMock()
        await websocket.received_message({"op": 2, "d": {}})
        assert not state.connected_user_ids

    async def test_immediate_upgrade_ends_downgrade(self):
        websocket, state = await _gateway()
        state.dave_downgraded = True
        await websocket.received_message({"op": 21, "d": {"transition_id": 0, "protocol_version": 1}})
        assert not state.dave_downgraded

    async def test_immediate_welcome_ends_downgrade(self):
        websocket, state = await _gateway()
        state.dave_downgraded = True
        state.dave_session = _session()
        await websocket.received_binary_message(_binary(30, b"welcome", 0))
        assert not state.dave_downgraded
        state.dave_session.set_passthrough_mode.assert_called_with(False, 10)

    async def test_own_commit_installs_keys(self):
        websocket, state = await _gateway()
        sender = ExternalSender()
        await websocket.received_binary_message(_binary(25, sender.package))
        peer = davey.DaveSession(1, USER_ID, CHANNEL_ID)
        peer.set_external_sender(sender.package)
        proposal = sender.add_proposal(peer.get_serialized_key_package())
        change = state.dave_session.process_proposals(davey.ProposalsOperationType.append, proposal)
        await websocket.received_binary_message(_binary(29, change.commit, 0))
        assert state.dave_session.can_encrypt

    async def test_ignored_commit_is_not_acknowledged(self):
        websocket, state = await _gateway()
        websocket.send_as_json.reset_mock()
        await websocket.received_binary_message(_binary(29, b"", 4))
        websocket.send_as_json.assert_not_awaited()
        assert not state.dave_pending_transitions

    async def test_invalid_welcome_resets_session(self, caplog):
        websocket, state = await _gateway()
        state.dave_pending_transitions[3] = 1
        await websocket.received_binary_message(_binary(30, b"\x00\x01", 3))
        websocket.send_as_json.assert_awaited_with({"op": 31, "d": {"transition_id": 3}})
        assert not state.dave_pending_transitions
        assert "resetting session" in caplog.text

    async def test_downgrade_and_upgrade(self):
        websocket, state, _ = await _welcome_bot(0)
        await websocket.received_message({"op": 21, "seq": 12, "d": {"transition_id": 5, "protocol_version": 0}})
        assert websocket.seq_ack == 12
        assert state.dave_session.can_passthrough(USER_ID)
        await websocket.received_message({"op": 22, "d": {"transition_id": 5}})
        assert state.dave_downgraded and not state.can_encrypt
        await websocket.received_message({"op": 24, "d": {"epoch": 1, "protocol_version": 1}})
        assert not state.can_encrypt
        await websocket.received_message({"op": 21, "d": {"transition_id": 6, "protocol_version": 1}})
        await websocket.received_message({"op": 22, "d": {"transition_id": 6}})
        assert not state.dave_downgraded
        assert state.can_encrypt and not state.dave_session.can_encrypt

    async def test_immediate_prepare_and_unknown_execute(self):
        websocket, state = await _gateway()
        await websocket.received_message({"op": 21, "d": {"transition_id": 0, "protocol_version": 1}})
        websocket._hook.assert_awaited()
        await websocket.received_message({"op": 22, "d": {"transition_id": 99}})
        assert not state.dave_pending_transitions

    async def test_reinit_without_protocol_enables_passthrough(self):
        _, state = await _gateway()
        state.dave_session = _session()
        state.dave_protocol_version = 0
        await state.reinit_dave_session()
        state.dave_session.set_passthrough_mode.assert_called_with(True)

    async def test_failed_transitions_are_discarded(self, caplog):
        websocket, state = await _gateway()
        state.dave_session = _session()
        state.dave_session.prepare_transition.side_effect = ValueError("bad")
        state.dave_session.execute_transition.side_effect = [False, ValueError("bad")]
        websocket.send_as_json.reset_mock()
        await websocket.received_message({"op": 21, "d": {"transition_id": 4, "protocol_version": 1}})
        websocket.send_as_json.assert_awaited_once_with({"op": 31, "d": {"transition_id": 4}})
        assert not state.dave_pending_transitions
        state.dave_pending_transitions[2] = 1
        await state._execute_transition(2)
        state.dave_pending_transitions[3] = 1
        await state._execute_transition(3)
        assert not state.dave_pending_transitions
        assert "Failed to prepare" in caplog.text
        assert "was not prepared" in caplog.text
        assert "Failed to execute" in caplog.text

    async def test_transport_only_session_is_marked_downgraded(self):
        websocket, state = await _gateway(0)
        assert state.dave_downgraded
        await websocket.received_binary_message(_binary(30, b"", 1))
        assert state.dave_session is None

    @pytest.mark.parametrize("can_encrypt", [True, False])
    async def test_outgoing_frames_wait_for_key(self, can_encrypt):
        _, state = await _gateway()
        state.dave_session = _session(can_encrypt=can_encrypt)
        state.dave_session.encrypt_opus.side_effect = lambda data: data
        client = VoiceClient.__new__(VoiceClient)
        client._connection = state
        state.mode = MODE
        client.sequence = client.timestamp = client._incr_nonce = 0
        state.send_packet = MagicMock()
        client.send_audio_packet(FRAME, encode=False)
        assert client.timestamp == 960
        if not can_encrypt:
            state.send_packet.assert_not_called()
            state.dave_session.encrypt_opus.assert_not_called()
            return
        wire = state.send_packet.call_args.args[0]
        assert PacketDecryptor(MODE, KEY).decrypt_rtp(rtp.decode_rtp(bytes(wire))) == FRAME

    def test_patch_is_idempotent(self):
        handler = DiscordVoiceWebSocket.received_binary_message
        dave.apply_dave_transition_patches()
        assert DiscordVoiceWebSocket.received_binary_message is handler


class TestReceive:
    def _decrypt(self, client, frame):
        stats = dave.ReceiveStats()
        return dave.decrypt_dave_frame(client, SSRC, frame, stats), stats.take_window()

    def test_decrypts_marked_frame(self):
        session = _session()
        frame, counts = self._decrypt(_client(session), SEALED)
        assert frame == FRAME and counts["dave_decrypted"] == 1
        session.decrypt.assert_called_once_with(USER_ID, davey.MediaType.audio, SEALED)

    def test_failed_frame_never_reaches_decoder(self, caplog):
        session = _session()
        session.decrypt.side_effect = ValueError("Failed to decrypt: NoDecryptorForUser")
        frame, counts = self._decrypt(_client(session), SEALED)
        assert frame == dave.OPUS_SILENCE and counts["dave_failed"] == 1
        assert "NoDecryptorForUser" in caplog.text

    @pytest.mark.parametrize("session", [None, _session(ready=False)])
    def test_marked_frame_dropped_without_keys(self, session):
        frame, counts = self._decrypt(_client(session), SEALED)
        assert frame == dave.OPUS_SILENCE and counts["dave_not_ready"] == 1

    def test_unknown_user_dropped(self):
        session = _session()
        session.get_user_ids.return_value = [BOT_ID]
        session.decrypt.side_effect = ValueError("NoDecryptorForUser")
        frame, counts = self._decrypt(_client(session, user_id=None), SEALED)
        assert frame == dave.OPUS_SILENCE and counts["dave_unknown_user"] == 1
        frame, counts = self._decrypt(_client(session, user_id=None), FRAME)
        assert frame == dave.OPUS_SILENCE and counts["dave_unknown_user"] == 1

    def test_silence_and_empty(self):
        session = _session()
        assert self._decrypt(_client(session), dave.OPUS_SILENCE)[0] == dave.OPUS_SILENCE
        assert self._decrypt(_client(session), b"")[0] == dave.OPUS_SILENCE
        session.decrypt.assert_not_called()

    def test_plain_frames_pass_through(self):
        assert self._decrypt(_client(None, 0), FRAME)[0] == FRAME
        assert self._decrypt(_client(_session(), 0), FRAME)[0] == FRAME
        rejecting = _session()
        rejecting.decrypt.side_effect = ValueError("UnencryptedWhenPassthroughDisabled")
        upgrading = _client(_session(ready=False))
        upgrading._connection.dave_downgraded = True
        for client in (_client(_session()), upgrading):
            frame, counts = self._decrypt(client, FRAME)
            assert frame == FRAME and counts["dave_passthrough"] == 1
        frame, counts = self._decrypt(_client(rejecting), FRAME)
        assert frame == dave.OPUS_SILENCE and counts["dave_failed"] == 1
        frame, counts = self._decrypt(_client(_session(ready=False)), FRAME)
        assert frame == dave.OPUS_SILENCE and counts["dave_not_ready"] == 1

    def test_padding(self):
        assert dave.strip_rtp_padding(b"") == b""
        assert dave.strip_rtp_padding(b"ab\x00\x02") == b"ab"
        assert dave.strip_rtp_padding(b"ab\x00") == b"ab\x00"
        assert dave.strip_rtp_padding(b"ab\x09") == b"ab\x09"

    def test_stats_levels(self, caplog):
        caplog.set_level(logging.INFO)
        dave.log_receive_stats(MagicMock(), 1)
        stats = dave.ReceiveStats()
        stats.log_window(1)
        assert not caplog.records
        stats.record("dave_decrypted")
        stats.log_window(1)
        assert caplog.records[-1].levelno == logging.INFO
        stats.record("decode_recovered")
        stats.log_window(1)
        assert caplog.records[-1].levelno == logging.WARNING
        assert "dave_decrypted=0" in caplog.records[-1].getMessage()


def _packet(sequence, payload=FRAME):
    packet = rtp.RTPPacket(struct.pack(">BBHII", 0x80, 0x78, sequence, sequence * 960, SSRC) + b"\x00")
    packet.decrypted_data = payload
    return packet


def _opus_error():
    return OpusError.__new__(OpusError, "corrupted stream")


@pytest.fixture
def decoder():
    reader = _reader(_client(None, 0))
    packet_decoder = reader.packet_router.get_decoder(SSRC)
    packet_decoder._decoder = MagicMock()
    return packet_decoder


class TestDecoder:
    def test_recovery_is_counted(self, decoder):
        decoder._decoder.decode.side_effect = [_opus_error(), b"pcm"]
        assert decoder._decode_packet(_packet(1))[1] == b"pcm"
        assert decoder.router.reader.receive_stats.take_window()["decode_recovered"] == 1

    def test_fake_packet_error_is_contained(self, decoder):
        decoder.push_packet(_packet(2))
        decoder._decoder.decode.side_effect = [_opus_error(), b"plc"]
        assert decoder._decode_packet(rtp.FakePacket(SSRC, 1, 960))[1] == b"plc"
        assert decoder.router.reader.receive_stats.take_window()["decode_recovered"] == 1

    def test_failed_recovery_is_counted_separately(self, decoder):
        decoder.push_packet(_packet(2))
        decoder._decoder.decode.side_effect = _opus_error()
        assert decoder._decode_packet(rtp.FakePacket(SSRC, 1, 960))[1] == b""
        with pytest.raises(OpusError):
            decoder._decode_packet(_packet(3))
        counts = decoder.router.reader.receive_stats.take_window()
        assert counts["decode_failed"] == 2 and counts["decode_recovered"] == 0

    def test_gap_keeps_buffered_packets(self, decoder):
        assert decoder._get_next_packet(0) is None
        decoder.push_packet(_packet(1))
        decoder.push_packet(_packet(2))
        assert decoder._get_next_packet(0).sequence == 1
        decoder._buffer.reset()
        decoder._buffer._last_tx_seq = 2
        for sequence in (5, 4, 6):
            decoder.push_packet(_packet(sequence))
        assert [decoder._get_next_packet(0).sequence for _ in range(3)] == [4, 5, 6]
        assert decoder.router.reader.receive_stats.take_window()["gap_skipped"] == 1

    def test_stat_without_reader_is_ignored(self):
        voice_recv_patches._record_stat(SimpleNamespace(), "gap_skipped")


def test_noise_is_filtered(caplog):
    caplog.set_level(logging.INFO)
    voice_recv_patches.silence_voice_recv_noise()
    reader_log = logging.getLogger("discord.ext.voice_recv.reader")
    gateway_log = logging.getLogger("discord.ext.voice_recv.gateway")
    reader_log.info("Received unexpected rtcp packet: type=%s, %s", 200, rtp.SenderReportPacket)
    gateway_log.info("WS payload has extra keys: %s", {"seq": 3})
    assert not caplog.records
    reader_log.info("Received unexpected rtcp packet: type=%s, %s", 203, object)
    reader_log.error("CryptoError decoding packet data")
    assert len(caplog.records) == 2
