import os
import asyncio
import tempfile
import logging
import re
import io
import wave
import struct
import time
from typing import Dict, Optional, Callable, Any, Set, List
from collections import deque
import aiohttp
import discord

logger = logging.getLogger(__name__)

MIN_AUDIO_CHUNKS = 10
MIN_PCM_BYTES = MIN_AUDIO_CHUNKS * 3840
MIN_SPEECH_RMS = 300
QUEUE_DISPLAY_LIMIT = 5
VOLUME_MIN = 0
VOLUME_MAX = 100
WAKE_WORD = 'tangerina'
OPUS_SILENCE = b'\xf8\xff\xfe'
LISTENING_DURATION = 5.0
CANCEL_KEYWORDS = ['cancel', 'cancelar', 'stop', 'parar', 'nevermind', 'esquece']
AUDIO_BUFFER_MAXLEN = 150
AUDIO_UTTERANCE_BUFFER_MAXLEN = int(os.getenv('VOICE_STT_UTTERANCE_BUFFER_CHUNKS', '500'))
AUDIO_SAMPLE_RATE = 48000
AUDIO_SAMPLE_WIDTH = 2
AUDIO_CHANNELS = 1
LISTENING_VOLUME = 20
CONNECTION_HEALTH_CHECK_INTERVAL = 5.0
CONNECTION_TIMEOUT = 10.0
VOICE_STT_WARMUP_SEC = float(os.getenv('VOICE_STT_WARMUP_SEC', '1.5'))
VOICE_STT_HANGOVER_SEC = float(os.getenv('VOICE_STT_HANGOVER_SEC', '0.4'))
VOICE_JOIN_READY_PHRASE = os.getenv('VOICE_JOIN_READY_PHRASE', 'Tangerina pronta.')
VOICE_RECONNECT_DEBOUNCE_SEC = float(os.getenv('VOICE_RECONNECT_DEBOUNCE_SEC', '10'))
VOICE_CRYPTO_RECONNECT_DEBOUNCE_SEC = float(os.getenv('VOICE_CRYPTO_RECONNECT_DEBOUNCE_SEC', '15'))
CRYPTO_ERROR_BURST_THRESHOLD = int(os.getenv('VOICE_CRYPTO_ERROR_BURST', '8'))
WHISPER_INITIAL_PROMPT = os.getenv(
    'WHISPER_INITIAL_PROMPT',
    (
        'Transcreva em português brasileiro. Comandos de voz para o assistente musical Tangerina: '
        'toca a música, para a música, pula a música, pausa a música, continua a música, '
        'fila de música, volume, tangerina.'
    ),
)

try:
    from discord.ext import voice_recv
    BaseSink = voice_recv.AudioSink
    from features.voice.voice_recv_patches import apply_voice_recv_patches
    apply_voice_recv_patches()
except ImportError:
    voice_recv = None
    BaseSink = object

try:
    from discord.opus import OpusError
except ImportError:
    OpusError = Exception

from features.voice.openai_whisper_api import (
    DEFAULT_WHISPER_LANGUAGE,
    TRANSCRIPTION_TIMEOUT,
    build_openai_whisper_client,
    transcribe_openai_whisper,
)
from features.voice.whisper_stt import (
    STT_TARGET_SAMPLE_RATE,
    VOICE_STT_MIN_COMMAND_SEC,
    WHISPER_WAKE_PROMPT,
    compute_clip_metrics,
    contains_wake_word,
    filter_transcript,
    log_clip_metrics,
    resample_mono_pcm,
    select_whisper_prompt,
)

try:
    import whisper
except ImportError:
    whisper = None

class VoiceCommandSink(BaseSink):
    VOICE_COMMANDS = {
        'play': ['toca', 'play', 'tocar'],
        'stop': ['para', 'stop', 'parar'],
        'skip': ['pula', 'skip', 'pular'],
        'pause': ['pausa', 'pause', 'pausar'],
        'resume': ['continua', 'resume', 'continuar'],
        'queue': ['fila', 'queue', 'fila de música'],
        'leave': ['sai', 'leave', 'sair'],
    }

    def __init__(
        self,
        bot_instance: Any,
        voice_client: Any,
        guild_id: int,
        zhipu_api_key: Optional[str],
        whisper_provider: str,
        music_service: Any,
        chatbot: Optional[Any] = None,
        tts_providers: Optional[Dict[str, Any]] = None,
        speak_tts_func: Optional[Callable] = None,
        openai_api_key: Optional[str] = None
    ):
        if voice_recv:
            super().__init__()
        self.bot = bot_instance
        self._voice_client = voice_client
        self.guild_id = guild_id
        self.audio_buffers: Dict[int, deque] = {}
        self.speaking_users: Set[int] = set()
        self.zhipu_api_key = zhipu_api_key
        self.whisper_provider = whisper_provider
        self.whisper_model: Optional[Any] = None
        self.whisper_api_url = os.getenv('WHISPER_API_URL', 'http://whisper-asr:5002')
        self.openai_api_key = openai_api_key
        self.music_service = music_service
        self.chatbot = chatbot
        self.tts_providers = tts_providers or {}
        self.speak_tts_func = speak_tts_func
        self.listening_mode: Dict[int, bool] = {}
        self._wake_listening_pending: Set[int] = set()
        self.listening_tasks: Dict[int, asyncio.Task] = {}
        self.original_volumes: Dict[int, float] = {}
        self.last_audio_timestamps: Dict[int, float] = {}
        self._reconnection_task: Optional[asyncio.Task] = None
        self._reconnecting: bool = False
        self._recovering_listener: bool = False
        self._health_monitor_started: bool = False
        self._transcribe_lock = asyncio.Lock()
        self._openai_whisper_client = None
        self._stt_accepting = True
        self._post_join_ignore_until = 0.0
        self._last_reconnect_attempt_at = 0.0
        self._last_crypto_reconnect_at = 0.0
        self._crypto_error_count = 0
        self._crypto_error_window_start = 0.0
        self._join_ready_task: Optional[asyncio.Task] = None
        self._pending_process_tasks: Dict[int, asyncio.Task] = {}
        self._validate_provider_config()

    def _validate_provider_config(self) -> None:
        if not self.zhipu_api_key and self.whisper_provider == 'zhipu':
            logger.warning("ZHIPU_API_KEY not set. GLM-ASR-2512 voice transcription unavailable.")
        if self.whisper_provider == 'openai' and whisper is None:
            logger.warning("openai-whisper package not installed. Whisper transcription unavailable.")
        if self.whisper_provider == 'openai-api' and not self.openai_api_key:
            logger.warning("OPENAI_API_KEY not set. OpenAI Whisper API transcription unavailable.")
        if self.whisper_provider == 'openai-api' and self.openai_api_key:
            logger.info("OpenAI Whisper API provider enabled (whisper-1)")
        if self.whisper_provider == 'sidecar':
            logger.info(f"Whisper sidecar provider enabled, API URL: {self.whisper_api_url}")
        if self.whisper_provider == 'two-stage':
            logger.info(
                "Two-stage Discord STT enabled: local sidecar for wake word, "
                "OpenAI Whisper API for command text"
            )
            if not self.openai_api_key:
                logger.warning(
                    "OPENAI_API_KEY not set; two-stage will fall back to local sidecar "
                    "transcription when a wake word is detected"
                )

    def wants_opus(self) -> bool:
        return False

    def _extract_pcm(self, data: Any) -> Optional[bytes]:
        pcm = getattr(data, 'pcm', None)
        return pcm if pcm else None

    def _has_speech_energy(self, pcm_audio: bytes) -> bool:
        try:
            import audioop
            return audioop.rms(pcm_audio, 2) >= MIN_SPEECH_RMS
        except (ImportError, AttributeError):
            return True

    def _get_event_loop(self) -> Optional[asyncio.AbstractEventLoop]:
        if hasattr(self, 'music_bot_ref') and self.music_bot_ref and getattr(self.music_bot_ref, 'main_loop', None):
            return self.music_bot_ref.main_loop
        return getattr(self.bot, 'loop', None)

    def _schedule_listen_recovery(self) -> None:
        loop = self._get_event_loop()
        if loop and loop.is_running():
            asyncio.run_coroutine_threadsafe(self._recover_listener(), loop)
        else:
            logger.error("No running event loop available to recover voice listener")

    def write(self, user: Optional[discord.Member], data: Any) -> None:
        if user is None:
            return
        if not self._health_monitor_started:
            self._start_health_monitor()
        try:
            packet = getattr(data, 'packet', None)
            if packet is not None and getattr(packet, 'decrypted_data', None) == OPUS_SILENCE:
                return
            pcm = self._extract_pcm(data)
            if pcm:
                if user.id not in self.audio_buffers:
                    buflen = (
                        AUDIO_UTTERANCE_BUFFER_MAXLEN
                        if user.id in self.speaking_users
                        else AUDIO_BUFFER_MAXLEN
                    )
                    self.audio_buffers[user.id] = deque(maxlen=buflen)
                elif user.id in self.speaking_users:
                    self._expand_audio_buffer_for_utterance(user.id)
                self.audio_buffers[user.id].append(pcm)
                self.last_audio_timestamps[user.id] = time.time()
        except OpusError as e:
            logger.error(f"OpusError in write() for user {user.id if user else None}: {e}")
            self._schedule_listen_recovery()
        except Exception as e:
            logger.error(f"Error in write() for user {user.id if user else None}: {e}")
            if "corrupted stream" in str(e).lower() or "opus" in str(e).lower():
                self._schedule_listen_recovery()

    if voice_recv:
        @voice_recv.AudioSink.listener()
        def on_voice_member_speaking_start(self, member: discord.Member) -> None:
            self.speaking_users.add(member.id)
            self._expand_audio_buffer_for_utterance(member.id)
            self._schedule_cancel_pending_process_task(member.id)

        @voice_recv.AudioSink.listener()
        def on_voice_member_speaking_stop(self, member: discord.Member) -> None:
            if member.id not in self.speaking_users:
                return
            self.speaking_users.remove(member.id)
            if not hasattr(self, 'music_bot_ref'):
                return
            music_bot = self.music_bot_ref
            loop = self._get_event_loop()
            if loop and loop.is_running():
                asyncio.run_coroutine_threadsafe(
                    self._schedule_process_speech_after_hangover(member),
                    loop,
                )
            else:
                logger.error("No running event loop available to process speech")

    def begin_post_join_stt_gate(self) -> None:
        self._stt_accepting = False
        self._post_join_ignore_until = time.monotonic() + VOICE_STT_WARMUP_SEC
        self.audio_buffers.clear()
        self.speaking_users.clear()
        self._wake_listening_pending.clear()
        for member_id in list(self._pending_process_tasks.keys()):
            task = self._pending_process_tasks.pop(member_id, None)
            if task and not task.done():
                task.cancel()

    def note_crypto_error(self) -> None:
        now = time.monotonic()
        if now - self._crypto_error_window_start > 10.0:
            self._crypto_error_window_start = now
            self._crypto_error_count = 0
        self._crypto_error_count += 1
        if self._crypto_error_count < CRYPTO_ERROR_BURST_THRESHOLD:
            return
        self._crypto_error_count = 0
        if now - self._last_crypto_reconnect_at < VOICE_CRYPTO_RECONNECT_DEBOUNCE_SEC:
            return
        self._last_crypto_reconnect_at = now
        logger.warning(
            "CryptoError burst on guild %s; scheduling voice listener recovery",
            self.guild_id,
        )
        self._schedule_listen_recovery()

    def schedule_join_ready_flow(self) -> None:
        loop = self._get_event_loop()
        if not loop or not loop.is_running():
            return
        if self._join_ready_task and not self._join_ready_task.done():
            self._join_ready_task.cancel()
        self.begin_post_join_stt_gate()
        self._join_ready_task = asyncio.run_coroutine_threadsafe(
            self._run_join_ready_flow(),
            loop,
        )

    async def _run_join_ready_flow(self) -> None:
        try:
            await self._play_join_ready_cue()
        finally:
            self._stt_accepting = True
            self._post_join_ignore_until = max(
                self._post_join_ignore_until,
                time.monotonic() + 0.3,
            )

    async def _play_join_ready_cue(self) -> None:
        if not self.speak_tts_func:
            await asyncio.sleep(VOICE_STT_WARMUP_SEC)
            return
        if 'piper' not in self.tts_providers or not self.tts_providers['piper']:
            await asyncio.sleep(VOICE_STT_WARMUP_SEC)
            return
        voice_client = self._voice_client
        if not voice_client or not voice_client.is_connected() or not voice_client.channel:
            await asyncio.sleep(VOICE_STT_WARMUP_SEC)
            return
        phrase = (VOICE_JOIN_READY_PHRASE or '').strip()
        if not phrase:
            await asyncio.sleep(VOICE_STT_WARMUP_SEC)
            return
        try:
            result = await self.speak_tts_func(
                self.guild_id,
                voice_client.channel.id,
                phrase,
                'piper',
            )
            if isinstance(result, dict) and not result.get('success', True):
                logger.warning(
                    "Join-ready TTS failed for guild %s: %s",
                    self.guild_id,
                    result.get('error'),
                )
                await asyncio.sleep(VOICE_STT_WARMUP_SEC)
                return
            deadline = time.monotonic() + 15.0
            while voice_client.is_playing() and time.monotonic() < deadline:
                await asyncio.sleep(0.1)
        except Exception as e:
            logger.warning("Join-ready TTS error for guild %s: %s", self.guild_id, e)
            await asyncio.sleep(VOICE_STT_WARMUP_SEC)

    def _expand_audio_buffer_for_utterance(self, member_id: int) -> None:
        buf = self.audio_buffers.get(member_id)
        if buf is not None and (
            buf.maxlen is None or buf.maxlen < AUDIO_UTTERANCE_BUFFER_MAXLEN
        ):
            self.audio_buffers[member_id] = deque(buf, maxlen=AUDIO_UTTERANCE_BUFFER_MAXLEN)

    def _reset_audio_buffer_after_utterance(self, member_id: int) -> None:
        maxlen = (
            AUDIO_UTTERANCE_BUFFER_MAXLEN
            if member_id in self.speaking_users
            else AUDIO_BUFFER_MAXLEN
        )
        self.audio_buffers[member_id] = deque(maxlen=maxlen)

    def _shrink_audio_buffer_if_idle(self, member_id: int) -> None:
        if member_id not in self.audio_buffers or member_id in self.speaking_users:
            return
        buf = self.audio_buffers[member_id]
        if buf.maxlen is not None and buf.maxlen > AUDIO_BUFFER_MAXLEN:
            self.audio_buffers[member_id] = deque(buf, maxlen=AUDIO_BUFFER_MAXLEN)

    def _effective_listening_mode(self, member_id: int, listening_at_capture: bool) -> bool:
        return (
            listening_at_capture
            or self.listening_mode.get(member_id, False)
            or member_id in self._wake_listening_pending
        )

    def _schedule_cancel_pending_process_task(self, member_id: int) -> None:
        loop = self._get_event_loop()
        if loop and loop.is_running():
            asyncio.run_coroutine_threadsafe(
                self._cancel_pending_process_task(member_id),
                loop,
            )
            return
        task = self._pending_process_tasks.pop(member_id, None)
        if task and not task.done():
            task.cancel()

    async def _cancel_pending_process_task(self, member_id: int) -> None:
        task = self._pending_process_tasks.pop(member_id, None)
        if task and not task.done():
            task.cancel()

    async def _schedule_process_speech_after_hangover(self, member: discord.Member) -> None:
        await self._cancel_pending_process_task(member.id)
        listening_at_speech_end = self.listening_mode.get(member.id, False)

        async def _run_after_hangover() -> None:
            try:
                if VOICE_STT_HANGOVER_SEC > 0:
                    await asyncio.sleep(VOICE_STT_HANGOVER_SEC)
                if member.id in self.speaking_users:
                    return
                self._pending_process_tasks.pop(member.id, None)
                await self.process_speech(
                    member,
                    listening_at_capture=listening_at_speech_end,
                )
            except asyncio.CancelledError:
                pass

        self._pending_process_tasks[member.id] = asyncio.create_task(_run_after_hangover())

    async def process_speech(
        self,
        member: discord.Member,
        *,
        listening_at_capture: Optional[bool] = None,
    ) -> None:
        if not self._stt_accepting:
            self._shrink_audio_buffer_if_idle(member.id)
            return
        if time.monotonic() < self._post_join_ignore_until:
            self._shrink_audio_buffer_if_idle(member.id)
            return
        if member.id not in self.audio_buffers:
            return
        audio_chunks = list(self.audio_buffers[member.id])
        self._reset_audio_buffer_after_utterance(member.id)
        if len(audio_chunks) < MIN_AUDIO_CHUNKS:
            return
        combined_pcm = b''.join(audio_chunks)
        if len(combined_pcm) < MIN_PCM_BYTES or not self._has_speech_energy(combined_pcm):
            return
        if listening_at_capture is None:
            listening_at_capture = self.listening_mode.get(member.id, False)
        stt_listening = self._effective_listening_mode(member.id, listening_at_capture)
        try:
            local_wake_detected = False
            stt_chunks_target = (
                STT_TARGET_SAMPLE_RATE if self.whisper_provider == 'two-stage' else AUDIO_SAMPLE_RATE
            )
            if self.whisper_provider == 'two-stage':
                audio_data = self._combine_audio_chunks(
                    audio_chunks,
                    target_sample_rate=stt_chunks_target if STT_TARGET_SAMPLE_RATE > 0 else AUDIO_SAMPLE_RATE,
                )
            else:
                audio_data = self._combine_audio_chunks(audio_chunks)
            mono_pcm = self._pcm_mono_from_chunks(audio_chunks)
            metrics = compute_clip_metrics(
                mono_pcm,
                audio_data,
                sample_rate=AUDIO_SAMPLE_RATE,
                sample_width=AUDIO_SAMPLE_WIDTH,
                channels=AUDIO_CHANNELS,
            )
            log_clip_metrics(metrics, guild_id=self.guild_id)
            whisper_prompt = select_whisper_prompt(
                WHISPER_INITIAL_PROMPT,
                metrics['duration_sec'],
            )
            async with self._transcribe_lock:
                stt_listening = self._effective_listening_mode(
                    member.id,
                    listening_at_capture,
                )
                if stt_listening:
                    await self._refresh_listening_timeout(member)
                if self.whisper_provider == 'two-stage':
                    text, local_wake_detected = await self._transcribe_two_stage(
                        audio_data,
                        whisper_prompt,
                        metrics,
                        member.id,
                        stt_listening,
                    )
                else:
                    text = await self._transcribe_audio(audio_data, whisper_prompt)
                    text = filter_transcript(text, WHISPER_INITIAL_PROMPT)
            if not text:
                if local_wake_detected:
                    await self._route_speech(
                        member,
                        "",
                        is_listening=stt_listening,
                        local_wake_detected=True,
                    )
                return
            logger.info(f"Transcribed from {member.display_name}: {text}")
            await self._route_speech(
                member,
                text,
                is_listening=stt_listening,
                local_wake_detected=local_wake_detected,
            )
        except Exception as e:
            logger.error(f"Error processing speech from {member.display_name}: {e}")
        finally:
            self._wake_listening_pending.discard(member.id)

    async def _route_speech(
        self,
        member: discord.Member,
        text: str,
        *,
        is_listening: Optional[bool] = None,
        local_wake_detected: bool = False,
    ) -> None:
        text_lower = text.lower().strip()
        if is_listening is None:
            is_listening = self.listening_mode.get(member.id, False)

        has_wake_route = local_wake_detected or WAKE_WORD in text_lower
        if has_wake_route:
            if WAKE_WORD in text_lower:
                wake_word_index = text_lower.find(WAKE_WORD)
                command_text = text[wake_word_index + len(WAKE_WORD):].strip()
                command_text = re.sub(r'^[,.\s]+', '', command_text)
            else:
                command_text = text.strip()

            if command_text and not is_listening:
                await self._handle_voice_command(member, command_text)
            elif not is_listening:
                await self._activate_listening_mode(member)
            elif is_listening:
                await self._handle_listening_mode(member, text.strip())
        elif is_listening:
            await self._handle_listening_mode(member, text.strip())
        else:
            await self._handle_voice_command(member, text.strip())

    def _pcm_mono_from_chunks(self, chunks: List[bytes]) -> bytes:
        combined = b''.join(chunks)
        try:
            import audioop
            return audioop.tomono(combined, AUDIO_SAMPLE_WIDTH, 1.0, 1.0)
        except (ImportError, AttributeError):
            stereo_samples = struct.unpack(f'<{len(combined)//2}h', combined)
            mono_samples = [
                (stereo_samples[i] + stereo_samples[i + 1]) // 2
                for i in range(0, len(stereo_samples) - 1, 2)
            ]
            return struct.pack(f'<{len(mono_samples)}h', *mono_samples)

    def _pcm_to_wav_buffer(
        self,
        mono_audio: bytes,
        *,
        sample_rate: int = AUDIO_SAMPLE_RATE,
    ) -> io.BytesIO:
        wav_buffer = io.BytesIO()
        with wave.open(wav_buffer, 'wb') as wav_file:
            wav_file.setnchannels(AUDIO_CHANNELS)
            wav_file.setsampwidth(AUDIO_SAMPLE_WIDTH)
            wav_file.setframerate(sample_rate)
            wav_file.writeframes(mono_audio)
        wav_buffer.seek(0)
        return wav_buffer

    def _combine_audio_chunks(
        self,
        chunks: List[bytes],
        *,
        target_sample_rate: Optional[int] = None,
    ) -> io.BytesIO:
        mono_audio = self._pcm_mono_from_chunks(chunks)
        output_rate = target_sample_rate or AUDIO_SAMPLE_RATE
        if (
            STT_TARGET_SAMPLE_RATE > 0
            and output_rate == STT_TARGET_SAMPLE_RATE
            and AUDIO_SAMPLE_RATE != output_rate
        ):
            mono_audio = resample_mono_pcm(
                mono_audio,
                sample_width=AUDIO_SAMPLE_WIDTH,
                channels=AUDIO_CHANNELS,
                input_rate=AUDIO_SAMPLE_RATE,
                output_rate=output_rate,
            )
        return self._pcm_to_wav_buffer(mono_audio, sample_rate=output_rate)

    def _load_whisper_model(self) -> Optional[Any]:
        if self.whisper_model is not None:
            return self.whisper_model
        if whisper is None:
            logger.error("openai-whisper package not available")
            return None
        try:
            logger.info("Loading Whisper model (medium) for Portuguese transcription...")
            self.whisper_model = whisper.load_model("medium")
            logger.info("Whisper model loaded successfully")
            return self.whisper_model
        except Exception as e:
            logger.error(f"Failed to load Whisper model: {e}")
            return None

    async def _transcribe_audio(
        self,
        audio_data: io.BytesIO,
        whisper_prompt: Optional[str] = None,
    ) -> Optional[str]:
        prompt = whisper_prompt if whisper_prompt is not None else WHISPER_INITIAL_PROMPT
        provider_map: Dict[str, Callable[[io.BytesIO, str], Any]] = {
            'openai-api': self._transcribe_openai_api,
            'openai': self._transcribe_openai_local,
            'sidecar': self._transcribe_sidecar,
            'zhipu': self._transcribe_zhipu,
            'two-stage': self._transcribe_two_stage_legacy_entry,
        }
        handler = provider_map.get(self.whisper_provider)
        if handler:
            return await handler(audio_data, prompt)
        logger.warning("Unknown WHISPER_PROVIDER %r, falling back to zhipu", self.whisper_provider)
        return await self._transcribe_zhipu(audio_data, prompt)

    def _get_openai_whisper_client(self):
        if self._openai_whisper_client is None:
            self._openai_whisper_client = build_openai_whisper_client(
                self.openai_api_key,
                timeout=TRANSCRIPTION_TIMEOUT,
            )
        return self._openai_whisper_client

    async def _transcribe_two_stage_legacy_entry(
        self,
        audio_data: io.BytesIO,
        whisper_prompt: str,
    ) -> Optional[str]:
        logger.warning(
            "_transcribe_audio called with two-stage provider; use process_speech path instead"
        )
        return await self._transcribe_sidecar(audio_data, whisper_prompt)

    async def _transcribe_two_stage(
        self,
        audio_data: io.BytesIO,
        whisper_prompt: str,
        metrics: Dict[str, Any],
        member_id: int,
        is_listening: bool = False,
    ) -> tuple[Optional[str], bool]:
        duration_sec = float(metrics.get('duration_sec') or 0.0)
        if is_listening:
            if duration_sec < VOICE_STT_MIN_COMMAND_SEC:
                logger.info(
                    "Skipping listening-window STT (duration %.2fs < %.2fs)",
                    duration_sec,
                    VOICE_STT_MIN_COMMAND_SEC,
                )
                return None, False
            if not self.openai_api_key:
                logger.warning(
                    "two-stage listening window: OPENAI_API_KEY missing; using local sidecar"
                )
                text = await self._transcribe_sidecar(audio_data, whisper_prompt)
                return filter_transcript(text, WHISPER_INITIAL_PROMPT), False
            text = await self._transcribe_openai_api(audio_data, whisper_prompt)
            return filter_transcript(text, WHISPER_INITIAL_PROMPT), False

        wake_audio = io.BytesIO(audio_data.getvalue())
        wake_audio.seek(0)
        wake_text = await self._transcribe_wake_local(wake_audio)
        wake_text = filter_transcript(wake_text, WHISPER_WAKE_PROMPT)
        if not wake_text or not contains_wake_word(wake_text, WAKE_WORD):
            return None, False
        self._wake_listening_pending.add(member_id)
        logger.info("Local wake stage detected wake word in: %r", wake_text)
        if duration_sec < VOICE_STT_MIN_COMMAND_SEC:
            return wake_text, True
        if not self.openai_api_key:
            logger.warning(
                "two-stage: OPENAI_API_KEY missing after wake; using local sidecar for utterance"
            )
            text = await self._transcribe_sidecar(audio_data, whisper_prompt)
            return filter_transcript(text, WHISPER_INITIAL_PROMPT), True
        command_audio = io.BytesIO(audio_data.getvalue())
        command_audio.seek(0)
        text = await self._transcribe_openai_api(command_audio, whisper_prompt)
        return filter_transcript(text, WHISPER_INITIAL_PROMPT), True

    async def _transcribe_wake_local(self, audio_data: io.BytesIO) -> Optional[str]:
        if self.whisper_provider == 'openai':
            return await self._transcribe_openai_local(audio_data, WHISPER_WAKE_PROMPT)
        return await self._transcribe_sidecar(
            audio_data,
            WHISPER_WAKE_PROMPT,
            force_local=True,
        )

    async def _transcribe_openai_api(self, audio_data: io.BytesIO, whisper_prompt: str) -> Optional[str]:
        if not self.openai_api_key:
            logger.error("OPENAI_API_KEY not set for OpenAI Whisper API")
            return None
        try:
            audio_data.seek(0)
            text = await asyncio.to_thread(
                transcribe_openai_whisper,
                self._get_openai_whisper_client(),
                audio_data,
                language=DEFAULT_WHISPER_LANGUAGE or None,
                prompt=whisper_prompt or None,
            )
            return text if text else None
        except Exception as e:
            logger.error(f"OpenAI Whisper API transcription error: {e}")
            return None

    async def _transcribe_openai_local(self, audio_data: io.BytesIO, whisper_prompt: str) -> Optional[str]:
        if whisper is None:
            logger.error("openai-whisper package not installed")
            return None
        model = self._load_whisper_model()
        if model is None:
            return None
        audio_data.seek(0)
        tmp_file_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp_file:
                tmp_file.write(audio_data.read())
                tmp_file_path = tmp_file.name
            result = await asyncio.to_thread(
                model.transcribe,
                tmp_file_path,
                language=DEFAULT_WHISPER_LANGUAGE or None,
                initial_prompt=whisper_prompt or None,
            )
            text = result.get('text', '').strip()
            return text if text else None
        except Exception as e:
            logger.error(f"Whisper transcription error: {e}")
            return None
        finally:
            self._cleanup_temp_file(tmp_file_path)

    async def _transcribe_sidecar(
        self,
        audio_data: io.BytesIO,
        whisper_prompt: str,
        *,
        force_local: bool = False,
    ) -> Optional[str]:
        audio_data.seek(0)
        audio_bytes = audio_data.read()
        url = f"{self.whisper_api_url.rstrip('/')}/transcribe"
        data = aiohttp.FormData()
        data.add_field('file', audio_bytes, filename='audio.wav', content_type='audio/wav')
        if whisper_prompt:
            data.add_field('prompt', whisper_prompt)
        if force_local:
            data.add_field('force_local', 'true')
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(url, data=data, timeout=aiohttp.ClientTimeout(total=TRANSCRIPTION_TIMEOUT)) as response:
                    if response.status == 200:
                        result = await response.json()
                        text = result.get('text', '').strip()
                        return text if text else None
                    error_text = await response.text()
                    logger.error(f"Whisper sidecar transcription error: HTTP {response.status} - {error_text}")
                    return None
        except asyncio.TimeoutError:
            logger.error("Whisper sidecar transcription timeout")
            return None
        except Exception as e:
            logger.error(f"Whisper sidecar transcription error: {e}")
            return None

    async def _transcribe_zhipu(self, audio_data: io.BytesIO, _whisper_prompt: str) -> Optional[str]:
        if not self.zhipu_api_key:
            return None
        audio_data.seek(0)
        audio_bytes = audio_data.read()
        url = "https://api.z.ai/api/paas/v4/audio/transcriptions"
        headers = {"Authorization": f"Bearer {self.zhipu_api_key}"}
        data = aiohttp.FormData()
        data.add_field('model', 'glm-asr-2512')
        data.add_field('stream', 'false')
        data.add_field('file', audio_bytes, filename='audio.wav', content_type='audio/wav')
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(url, headers=headers, data=data, timeout=aiohttp.ClientTimeout(total=TRANSCRIPTION_TIMEOUT)) as response:
                    if response.status == 200:
                        result = await response.json()
                        text = result.get('text', '')
                        return text if text else None
                    error_text = await response.text()
                    logger.error(f"GLM-ASR-2512 transcription error: HTTP {response.status} - {error_text}")
                    return None
        except asyncio.TimeoutError:
            logger.error("GLM-ASR-2512 transcription timeout")
            return None
        except Exception as e:
            logger.error(f"GLM-ASR-2512 transcription error: {e}")
            return None

    def _cleanup_temp_file(self, file_path: Optional[str]) -> None:
        if file_path:
            try:
                os.unlink(file_path)
            except Exception:
                pass

    def _get_text_channel(self) -> Optional[discord.TextChannel]:
        guild = self.bot.get_guild(self.guild_id)
        if not guild:
            return None
        return next((ch for ch in guild.text_channels if ch.permissions_for(guild.me).send_messages), None)

    async def _handle_voice_command(self, member: discord.Member, text: str) -> None:
        text_channel = self._get_text_channel()
        if not text_channel:
            return
        text_lower = text.lower().strip()
        command_handlers = {
            'play': self._handle_play,
            'stop': self._handle_stop,
            'skip': self._handle_skip,
            'pause': self._handle_pause,
            'resume': self._handle_resume,
            'queue': self._handle_queue,
            'leave': self._handle_leave,
        }
        for cmd, keywords in self.VOICE_COMMANDS.items():
            if any(word in text_lower for word in keywords):
                await command_handlers[cmd](text_channel, text_lower)
                return
        if 'volume' in text_lower:
            await self._handle_volume(text_channel, text_lower)

    async def _handle_play(self, channel: discord.TextChannel, text: str) -> None:
        query = re.sub(r'\b(toca|play|tocar)\b', '', text).strip()
        if not query:
            return
        try:
            result = await self.music_service.play_music(self.guild_id, channel.id, query)
            await channel.send(result.get('message', 'Comando executado'))
        except Exception as e:
            logger.error(f"Error executing play command: {e}")
            await channel.send("Erro ao tocar música")

    async def _handle_stop(self, channel: discord.TextChannel, _: str) -> None:
        result = await self.music_service.stop_music(self.guild_id)
        await channel.send(result.get('message', 'Música parada'))

    async def _handle_skip(self, channel: discord.TextChannel, _: str) -> None:
        result = await self.music_service.skip_music(self.guild_id)
        await channel.send(result.get('message', 'Música pulada'))

    async def _handle_pause(self, channel: discord.TextChannel, _: str) -> None:
        result = await self.music_service.pause_music(self.guild_id)
        await channel.send(result.get('message', 'Música pausada'))

    async def _handle_resume(self, channel: discord.TextChannel, _: str) -> None:
        result = await self.music_service.resume_music(self.guild_id)
        await channel.send(result.get('message', 'Música retomada'))

    async def _handle_queue(self, channel: discord.TextChannel, _: str) -> None:
        result = await self.music_service.get_queue(self.guild_id)
        queue = result.get('queue', [])
        if not queue:
            await channel.send("Fila vazia")
            return
        queue_text = "\n".join([f"{i+1}. {song.get('title', 'Unknown')}" for i, song in enumerate(queue[:QUEUE_DISPLAY_LIMIT])])
        await channel.send(f"Fila:\n```{queue_text}```")

    async def _handle_leave(self, channel: discord.TextChannel, _: str) -> None:
        result = await self.music_service.leave_music(self.guild_id)
        await channel.send(result.get('message', 'Saindo do canal'))

    async def _handle_volume(self, channel: discord.TextChannel, text: str) -> None:
        volume_match = re.search(r'\d+', text)
        if not volume_match:
            return
        volume = int(volume_match.group())
        if not (VOLUME_MIN <= volume <= VOLUME_MAX):
            return
        result = await self.music_service.set_volume(self.guild_id, volume)
        await channel.send(result.get('message', f'Volume ajustado para {volume}%'))

    async def _get_current_volume(self) -> Optional[float]:
        vc = self.music_service.music_bot.voice_clients.get(self.guild_id)
        if not vc or not vc.source or not isinstance(vc.source, discord.PCMVolumeTransformer):
            return None
        return vc.source.volume * 100

    async def _cancel_listening_task(self, member_id: int) -> None:
        if member_id not in self.listening_tasks:
            return
        task = self.listening_tasks.pop(member_id)
        if not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    async def _refresh_listening_timeout(self, member: discord.Member) -> None:
        if not self.listening_mode.get(member.id, False):
            return
        await self._cancel_listening_task(member.id)

        async def listening_timeout():
            await asyncio.sleep(LISTENING_DURATION)
            if self.listening_mode.get(member.id, False):
                await self._deactivate_listening_mode(member)

        self.listening_tasks[member.id] = asyncio.create_task(listening_timeout())

    async def _activate_listening_mode(self, member: discord.Member) -> None:
        current_volume = await self._get_current_volume()
        if current_volume is None:
            logger.warning(f"Cannot activate listening mode for {member.display_name}: no music source available (volume cannot be adjusted)")
            return
        self.original_volumes[member.id] = current_volume
        self.listening_mode[member.id] = True
        await self.music_service.set_volume(self.guild_id, LISTENING_VOLUME)
        logger.info(f"Activated listening mode for {member.display_name}, volume lowered to {LISTENING_VOLUME}")
        await self._refresh_listening_timeout(member)

    async def _deactivate_listening_mode(self, member: discord.Member) -> None:
        if not self.listening_mode.get(member.id, False):
            return
        self.listening_mode[member.id] = False
        await self._cancel_listening_task(member.id)
        original_volume = self.original_volumes.pop(member.id, None)
        if original_volume is not None:
            await self.music_service.set_volume(self.guild_id, int(original_volume))
            logger.info(f"Deactivated listening mode for {member.display_name}, volume restored to {int(original_volume)}")

    async def _handle_listening_mode(self, member: discord.Member, text: str) -> None:
        text_lower = text.lower().strip()
        if any(keyword in text_lower for keyword in CANCEL_KEYWORDS):
            await self._deactivate_listening_mode(member)
            return
        await self._cancel_listening_task(member.id)
        await self._deactivate_listening_mode(member)
        if not self.chatbot:
            return
        try:
            response = await self._generate_chatbot_response(member, text)
            if not response:
                return
            text_channel = self._get_text_channel()
            if not text_channel:
                return
            await text_channel.send(response)
            await self._speak_response_if_enabled(response)
        except Exception as e:
            logger.error(f"Chatbot error in listening mode: {e}")

    async def _generate_chatbot_response(self, member: discord.Member, text: str) -> Optional[str]:
        if not self.chatbot.memory_manager:
            return await self.chatbot.generate_response(text)
        retrieved_memories = await self.chatbot.memory_manager.retrieve_context(
            text, self.guild_id, None, member.id
        )
        if not isinstance(retrieved_memories, dict):
            retrieved_memories = {"recent": [], "semantic": retrieved_memories if isinstance(retrieved_memories, list) else []}
        response = await self.chatbot.generate_response_with_tools(
            text, [], self.guild_id, None, member.id, {}, retrieved_memories
        )
        if isinstance(response, tuple):
            response, tool_calls = response
        else:
            tool_calls = []
        await self.chatbot.memory_manager.store_conversation(
            text, response, self.guild_id, None, member.id, tool_calls
        )
        return response

    async def _speak_response_if_enabled(self, response: str) -> None:
        if 'piper' not in self.tts_providers or not self.tts_providers['piper'] or not self.speak_tts_func:
            return
        voice_client = self.music_service.music_bot.voice_clients.get(self.guild_id)
        if voice_client and voice_client.is_connected():
            await self.speak_tts_func(self.guild_id, voice_client.channel.id, response, 'piper')

    def _start_health_monitor(self) -> None:
        if self._health_monitor_started:
            return
        if self._reconnection_task is not None and not self._reconnection_task.done():
            self._health_monitor_started = True
            return
        self._health_monitor_started = True
        loop = self._get_event_loop()
        if loop and loop.is_running():
            async def start_monitor():
                try:
                    self._reconnection_task = asyncio.create_task(self._check_connection_health())
                except Exception as e:
                    logger.error(f"Error starting health monitor: {e}")
            asyncio.run_coroutine_threadsafe(start_monitor(), loop)
        else:
            try:
                current_loop = asyncio.get_running_loop()
                self._reconnection_task = asyncio.create_task(self._check_connection_health())
            except RuntimeError:
                pass

    def _listener_inactive(self) -> bool:
        vc = self._voice_client
        if not vc or not vc.is_connected():
            return False
        if hasattr(vc, 'is_listening') and not vc.is_listening():
            return True
        reader = getattr(vc, '_reader', None)
        return bool(reader and getattr(reader, 'error', None))

    async def _restart_listening(self) -> bool:
        vc = self._voice_client
        if not vc or not vc.is_connected() or not hasattr(vc, 'listen'):
            return False
        try:
            vc.listen(self)
            logger.info(f"Restarted voice listening for guild {self.guild_id}")
            return True
        except Exception as e:
            logger.error(f"Failed to restart voice listening for guild {self.guild_id}: {e}")
            return False

    async def _recover_listener(self) -> None:
        if self._reconnecting or self._recovering_listener:
            return
        self._recovering_listener = True
        try:
            if await self._restart_listening() and not self._listener_inactive():
                return
            await self._trigger_reconnection()
        finally:
            self._recovering_listener = False

    async def _check_connection_health(self) -> None:
        while True:
            try:
                await asyncio.sleep(CONNECTION_HEALTH_CHECK_INTERVAL)
                if not self._voice_client or not self._voice_client.is_connected():
                    continue
                if self._listener_inactive():
                    logger.warning(
                        "Voice listener inactive for guild %s, recovering",
                        self.guild_id,
                    )
                    await self._recover_listener()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in health check: {e}")

    async def _trigger_reconnection(self) -> None:
        if self._reconnecting:
            return
        now = time.monotonic()
        if now - self._last_reconnect_attempt_at < VOICE_RECONNECT_DEBOUNCE_SEC:
            logger.info(
                "Skipping voice reconnect for guild %s (debounced)",
                self.guild_id,
            )
            return
        self._last_reconnect_attempt_at = now
        self._reconnecting = True
        try:
            await self._reconnect_voice_client()
        finally:
            self._reconnecting = False

    async def _reconnect_voice_client(self) -> bool:
        if not hasattr(self, 'music_bot_ref') or not self.music_bot_ref:
            logger.error("Cannot reconnect: music_bot_ref not available")
            return False
        if not self._voice_client:
            logger.error("Cannot reconnect: voice_client not available")
            return False
        channel = self._voice_client.channel
        if not channel:
            logger.error("Cannot reconnect: voice channel not available")
            return False
        try:
            guild_id = self.guild_id
            logger.info(f"Reconnecting voice client for guild {guild_id}")
            if self._voice_client.is_connected():
                await self._voice_client.disconnect(force=True)
            await asyncio.sleep(1)
            vc = await self.music_bot_ref.reconnect_voice_client(guild_id, channel=channel)
            if vc:
                self._voice_client = vc
                self.last_audio_timestamps.clear()
                for member_id in list(self._pending_process_tasks.keys()):
                    await self._cancel_pending_process_task(member_id)
                self.schedule_join_ready_flow()
                logger.info(f"Successfully reconnected voice client for guild {guild_id}")
                return True
            else:
                logger.error(f"Failed to reconnect voice client for guild {guild_id}")
                return False
        except Exception as e:
            logger.error(f"Error during reconnection: {e}")
            return False

    def cleanup(self) -> None:
        if self._reconnection_task and not self._reconnection_task.done():
            try:
                self._reconnection_task.cancel()
            except Exception as e:
                logger.warning(f"Error canceling reconnection task in cleanup: {e}")
        self.audio_buffers.clear()
        self.speaking_users.clear()
        for task in list(self.listening_tasks.values()):
            if not task.done():
                try:
                    task.cancel()
                except Exception as e:
                    logger.warning(f"Error canceling task in cleanup: {e}")
        self.listening_tasks.clear()
        self.listening_mode.clear()
        self._wake_listening_pending.clear()
        self.original_volumes.clear()
        self.last_audio_timestamps.clear()
        for member_id in list(self._pending_process_tasks.keys()):
            task = self._pending_process_tasks.pop(member_id, None)
            if task and not task.done():
                task.cancel()
        self._pending_process_tasks.clear()
