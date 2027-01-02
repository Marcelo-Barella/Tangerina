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
from collections import Counter
import aiohttp
import discord

logger = logging.getLogger(__name__)

MIN_AUDIO_CHUNKS = 10
MIN_PCM_BYTES = MIN_AUDIO_CHUNKS * 3840
QUEUE_DISPLAY_LIMIT = 5
VOLUME_MIN = 0
VOLUME_MAX = 100
OPUS_SILENCE = b'\xf8\xff\xfe'
LISTENING_DURATION = 5.0
CANCEL_KEYWORDS = ['cancel', 'cancelar', 'stop', 'parar', 'nevermind', 'esquece']
GLM_ASR_MAX_CLIP_SEC = 30.0
LISTENING_BUSY_POLL_SEC = 0.25
AUDIO_SAMPLE_RATE = 48000
AUDIO_SAMPLE_WIDTH = 2
AUDIO_CHANNELS = 1
CAPTURE_CHANNELS = 2
LISTENING_VOLUME = 20
CONNECTION_HEALTH_CHECK_INTERVAL = 5.0
CONNECTION_TIMEOUT = 10.0
VOICE_STT_WARMUP_SEC = float(os.getenv('VOICE_STT_WARMUP_SEC', '1.5'))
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

from chatbot.provider_errors import ProviderError
from chatbot.xai_config import xai_fallback_reason, xai_setting
from features.voice_perf import (
    record_provider_fallback,
    current_utterance_id,
    record_error,
    record_sidecar_model,
    utterance_headers,
    utterance_scope,
    voice_stage,
    wav_duration_ms,
    whisper_sidecar_model,
)
from features.voice.chimes import (
    CHIME_CAPTURE_GUARD_SEC,
    FALLING_CHIME,
    RISING_CHIME,
    is_chime_echo,
    play_chime,
)
from features.voice.openai_whisper_api import (
    DEFAULT_WHISPER_LANGUAGE,
    TRANSCRIPTION_TIMEOUT,
    WHISPER_API_MODEL,
    build_openai_whisper_client,
    transcribe_openai_whisper,
)
from features.voice.wake_word import WAKE_WORD, command_after_wake_word
from features.voice.whisper_stt import (
    compute_clip_metrics,
    filter_transcript,
    log_clip_metrics,
    select_whisper_prompt,
)
from features.voice.xai_stt import DEFAULT_XAI_STT_MODEL, transcribe_xai
from features.voice.dave import log_receive_stats
from features.voice.clip_splitter import transcribe_in_parts
from features.voice.utterance_capture import SpeakerCapture, Utterance, UtteranceCapture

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
        self.audio_buffers: Dict[int, List[bytes]] = {}
        self._capture = UtteranceCapture(self.audio_buffers)
        self._utterances_in_flight: Counter = Counter()
        self._delivery_tasks: Set[asyncio.Task] = set()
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
        self.listening_tasks: Dict[int, asyncio.Task] = {}
        self.listening_utterance_ids: Dict[int, Optional[str]] = {}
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
        self._chime_guard_until = 0.0
        self._end_chime_played: Set[int] = set()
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

    def wants_opus(self) -> bool:
        return False

    def _extract_pcm(self, data: Any) -> Optional[bytes]:
        pcm = getattr(data, 'pcm', None)
        return pcm if pcm else None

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
            self._hold_unmapped_frame(data)
            return
        if not self._health_monitor_started:
            self._start_health_monitor()
        try:
            packet = getattr(data, 'packet', None)
            if packet is not None and getattr(packet, 'decrypted_data', None) == OPUS_SILENCE:
                return
            pcm = self._extract_pcm(data)
            if pcm:
                now = time.monotonic()
                speaker = self._capture.push(
                    user, pcm, now, now < self._chime_guard_until, getattr(packet, 'ssrc', None),
                )
                if speaker is not None:
                    self._start_utterance_watch(speaker)
                self.last_audio_timestamps[user.id] = time.time()
        except OpusError as e:
            logger.error(f"OpusError in write() for user {user.id if user else None}: {e}")
            self._schedule_listen_recovery()
        except Exception as e:
            logger.error(f"Error in write() for user {user.id if user else None}: {e}")
            if "corrupted stream" in str(e).lower() or "opus" in str(e).lower():
                self._schedule_listen_recovery()

    def _hold_unmapped_frame(self, data: Any) -> None:
        packet = getattr(data, 'packet', None)
        ssrc = getattr(packet, 'ssrc', None)
        pcm = self._extract_pcm(data)
        if not isinstance(ssrc, int) or not isinstance(pcm, bytes) or not pcm:
            return
        if getattr(packet, 'decrypted_data', None) == OPUS_SILENCE:
            return
        now = time.monotonic()
        self._capture.hold_unmapped(ssrc, pcm, now, now < self._chime_guard_until)

    def _start_utterance_watch(self, speaker: SpeakerCapture) -> None:
        if not hasattr(self, 'music_bot_ref'):
            return
        loop = self._get_event_loop()
        if loop and loop.is_running():
            asyncio.run_coroutine_threadsafe(self._watch_utterance(speaker), loop)
        else:
            self._capture.take(speaker.member)
            logger.error("No running event loop available to process speech")

    async def _watch_utterance(self, speaker: SpeakerCapture) -> None:
        while True:
            utterance, remaining = self._capture.poll(speaker, time.monotonic())
            if utterance is not None:
                self._deliver_utterance(utterance)
            if remaining <= 0:
                return
            await asyncio.sleep(remaining)

    def _deliver_utterance(self, utterance: Utterance) -> None:
        member_id = utterance.member.id
        self._utterances_in_flight[member_id] += 1
        task = asyncio.create_task(self.process_speech(utterance.member, utterance))
        self._delivery_tasks.add(task)
        task.add_done_callback(lambda done: self._finish_delivery(member_id, done))

    def _finish_delivery(self, member_id: int, task: asyncio.Task) -> None:
        self._delivery_tasks.discard(task)
        self._utterances_in_flight[member_id] -= 1
        if not task.cancelled() and task.exception() is not None:
            logger.error(f"Error delivering utterance for user {member_id}: {task.exception()}")

    def _is_mid_utterance(self, member_id: int) -> bool:
        return self._capture.is_active(member_id) or self._utterances_in_flight[member_id] > 0

    def begin_post_join_stt_gate(self) -> None:
        self._stt_accepting = False
        self._post_join_ignore_until = time.monotonic() + VOICE_STT_WARMUP_SEC
        self._capture.clear()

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
        tts_provider = self._voice_tts_provider()
        if not self.tts_providers.get(tts_provider):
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
                tts_provider,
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

    async def process_speech(self, member: discord.Member, utterance: Optional[Utterance] = None) -> None:
        log_receive_stats(self._voice_client, self.guild_id)
        utterance = utterance or self._capture.take(member)
        if not self._stt_accepting:
            return
        if utterance is None:
            return
        ended_at = time.monotonic() if utterance.ended_at is None else utterance.ended_at
        if ended_at < self._post_join_ignore_until:
            return
        audio_chunks = utterance.frames
        overlaps_chime = utterance.overlaps_chime
        if len(audio_chunks) < MIN_AUDIO_CHUNKS:
            return
        combined_pcm = b''.join(audio_chunks)
        if len(combined_pcm) < MIN_PCM_BYTES or not utterance.has_speech():
            return
        if overlaps_chime and is_chime_echo(combined_pcm):
            return
        self._play_end_of_utterance_chime(member.id)
        with utterance_scope(self._pending_utterance_id(member.id)):
            await self._process_utterance(member, audio_chunks, combined_pcm)

    def _pending_utterance_id(self, member_id: int) -> Optional[str]:
        if not self.listening_mode.get(member_id, False):
            return None
        return self.listening_utterance_ids.get(member_id)

    async def _process_utterance(self, member: discord.Member, audio_chunks: List[bytes], combined_pcm: bytes) -> None:
        try:
            audio_data = self._combine_audio_chunks(audio_chunks)
            metrics = compute_clip_metrics(
                combined_pcm,
                audio_data,
                sample_rate=AUDIO_SAMPLE_RATE,
                sample_width=AUDIO_SAMPLE_WIDTH,
                channels=CAPTURE_CHANNELS,
            )
            log_clip_metrics(metrics, guild_id=self.guild_id)
            whisper_prompt = select_whisper_prompt(
                WHISPER_INITIAL_PROMPT,
                metrics['duration_sec'],
            )
            async with self._transcribe_lock:
                text = await self._transcribe_audio(audio_data, whisper_prompt)
            if not (text or '').strip():
                logger.info(
                    "guild=%s Empty transcript from %s: provider=%s duration=%.2fs rms=%s",
                    self.guild_id,
                    member.display_name,
                    self.whisper_provider,
                    metrics['duration_sec'],
                    metrics['rms'],
                )
            text = filter_transcript(text, WHISPER_INITIAL_PROMPT)
            if not text:
                self._end_chime_played.discard(member.id)
                return
            logger.info(f"Transcribed from {member.display_name}: {text}")
            await self._route_speech(member, text)
        except Exception as e:
            self._end_chime_played.discard(member.id)
            logger.error(f"Error processing speech from {member.display_name}: {e}")

    async def _route_speech(self, member: discord.Member, text: str) -> None:
        with voice_stage('wake', 'keyword', WAKE_WORD, text=text):
            command_text = command_after_wake_word(text)
            is_listening = self.listening_mode.get(member.id, False)
        
        if command_text is not None:
            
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

    def _combine_audio_chunks(self, chunks: List[bytes]) -> io.BytesIO:
        combined = b''.join(chunks)
        try:
            import audioop
            mono_audio = audioop.tomono(combined, 2, 0.5, 0.5)
        except (ImportError, AttributeError):
            stereo_samples = struct.unpack(f'<{len(combined)//2}h', combined)
            mono_samples = [(stereo_samples[i] + stereo_samples[i + 1]) // 2
                          for i in range(0, len(stereo_samples) - 1, 2)]
            mono_audio = struct.pack(f'<{len(mono_samples)}h', *mono_samples)
        wav_buffer = io.BytesIO()
        with wave.open(wav_buffer, 'wb') as wav_file:
            wav_file.setnchannels(AUDIO_CHANNELS)
            wav_file.setsampwidth(AUDIO_SAMPLE_WIDTH)
            wav_file.setframerate(AUDIO_SAMPLE_RATE)
            wav_file.writeframes(mono_audio)
        wav_buffer.seek(0)
        return wav_buffer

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
            'xai': self._transcribe_xai,
        }
        handler = provider_map.get(self.whisper_provider)
        provider = self.whisper_provider if handler else 'zhipu'
        fallback_reason = xai_fallback_reason('WHISPER_PROVIDER') if handler else 'unknown_provider'
        with voice_stage(
            'stt',
            provider,
            self._stt_model(provider),
            audio_in_ms=wav_duration_ms(audio_data),
            fallback_reason=fallback_reason,
        ) as perf:
            if not handler:
                logger.warning("Unknown WHISPER_PROVIDER %r, falling back to zhipu", self.whisper_provider)
                handler = self._transcribe_zhipu
            text = await handler(audio_data, prompt)
            perf.set_text(text)
            return text

    def _stt_model(self, provider: str) -> str:
        models: Dict[str, Callable[[], str]] = {
            'openai-api': lambda: WHISPER_API_MODEL,
            'openai': lambda: 'medium',
            'sidecar': whisper_sidecar_model,
            'zhipu': lambda: 'glm-asr-2512',
            'xai': lambda: xai_setting('XAI_STT_MODEL', DEFAULT_XAI_STT_MODEL),
        }
        return models[provider]()

    def _get_openai_whisper_client(self):
        if self._openai_whisper_client is None:
            self._openai_whisper_client = build_openai_whisper_client(
                self.openai_api_key,
                timeout=TRANSCRIPTION_TIMEOUT,
            )
        return self._openai_whisper_client

    async def _transcribe_openai_api(self, audio_data: io.BytesIO, whisper_prompt: str) -> Optional[str]:
        if not self.openai_api_key:
            logger.error("OPENAI_API_KEY not set for OpenAI Whisper API")
            record_error('missing_key')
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
            record_error(e)
            return None

    async def _transcribe_xai(self, audio_data: io.BytesIO, whisper_prompt: str) -> Optional[str]:
        try:
            text = await asyncio.to_thread(
                transcribe_xai, audio_data.getvalue(), DEFAULT_WHISPER_LANGUAGE or None
            )
            return text or None
        except ProviderError as e:
            logger.warning(f"xAI STT transcription error ({e.reason}), falling back to local Whisper: {e}")
            record_provider_fallback('sidecar', os.getenv('WHISPER_MODEL', 'base'), e.reason)
            return await self._transcribe_sidecar(audio_data, whisper_prompt)
        except Exception as e:
            logger.error(f"xAI STT transcription error: {e}")
            record_error(e)
            return None

    async def _transcribe_openai_local(self, audio_data: io.BytesIO, whisper_prompt: str) -> Optional[str]:
        if whisper is None:
            logger.error("openai-whisper package not installed")
            record_error('missing_dependency')
            return None
        model = self._load_whisper_model()
        if model is None:
            record_error('model_load_failed')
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
            record_error(e)
            return None
        finally:
            self._cleanup_temp_file(tmp_file_path)

    async def _transcribe_sidecar(self, audio_data: io.BytesIO, whisper_prompt: str) -> Optional[str]:
        audio_data.seek(0)
        audio_bytes = audio_data.read()
        url = f"{self.whisper_api_url.rstrip('/')}/transcribe"
        data = aiohttp.FormData()
        data.add_field('file', audio_bytes, filename='audio.wav', content_type='audio/wav')
        if whisper_prompt:
            data.add_field('prompt', whisper_prompt)
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(url, headers=utterance_headers(), data=data, timeout=aiohttp.ClientTimeout(total=TRANSCRIPTION_TIMEOUT)) as response:
                    record_sidecar_model(response.headers)
                    if response.status == 200:
                        result = await response.json()
                        text = result.get('text', '').strip()
                        return text if text else None
                    error_text = await response.text()
                    logger.error(f"Whisper sidecar transcription error: HTTP {response.status} - {error_text}")
                    record_error(f'http_{response.status}')
                    return None
        except asyncio.TimeoutError:
            logger.error("Whisper sidecar transcription timeout")
            record_error('timeout')
            return None
        except Exception as e:
            logger.error(f"Whisper sidecar transcription error: {e}")
            record_error(e)
            return None

    async def _transcribe_zhipu(self, audio_data: io.BytesIO, whisper_prompt: str) -> Optional[str]:
        text = await transcribe_in_parts(
            self._transcribe_zhipu_clip,
            audio_data,
            whisper_prompt,
            GLM_ASR_MAX_CLIP_SEC,
            AUDIO_SAMPLE_RATE * AUDIO_SAMPLE_WIDTH * AUDIO_CHANNELS,
        )
        return text or None

    async def _transcribe_zhipu_clip(self, audio_data: io.BytesIO, _whisper_prompt: str) -> Optional[str]:
        if not self.zhipu_api_key:
            record_error('missing_key')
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
                        return result.get('text') or ''
                    error_text = await response.text()
                    logger.error(f"GLM-ASR-2512 transcription error: HTTP {response.status} - {error_text}")
                    record_error(f'http_{response.status}')
                    return None
        except asyncio.TimeoutError:
            logger.error("GLM-ASR-2512 transcription timeout")
            record_error('timeout')
            return None
        except Exception as e:
            logger.error(f"GLM-ASR-2512 transcription error: {e}")
            record_error(e)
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

    def _play_chime(self, chime: bytes) -> None:
        try:
            if play_chime(self._voice_client, chime):
                self._chime_guard_until = time.monotonic() + CHIME_CAPTURE_GUARD_SEC
        except Exception as e:
            logger.warning("Failed to play chime for guild %s: %s", self.guild_id, e)

    def _play_end_of_utterance_chime(self, member_id: int) -> None:
        if not self.listening_mode.get(member_id, False) or member_id in self._end_chime_played:
            return
        self._end_chime_played.add(member_id)
        self._play_chime(FALLING_CHIME)

    async def _activate_listening_mode(self, member: discord.Member) -> None:
        current_volume = await self._get_current_volume()
        if current_volume is None:
            logger.warning(f"Cannot activate listening mode for {member.display_name}: no music source available (volume cannot be adjusted)")
            return
        self.original_volumes[member.id] = current_volume
        self.listening_mode[member.id] = True
        self.listening_utterance_ids[member.id] = current_utterance_id()
        await self.music_service.set_volume(self.guild_id, LISTENING_VOLUME)
        logger.info(f"Activated listening mode for {member.display_name}, volume lowered to {LISTENING_VOLUME}")
        self._end_chime_played.discard(member.id)
        self._play_chime(RISING_CHIME)
        await self._cancel_listening_task(member.id)
        async def listening_timeout():
            await asyncio.sleep(LISTENING_DURATION)
            while self._is_mid_utterance(member.id):
                await asyncio.sleep(LISTENING_BUSY_POLL_SEC)
            if self.listening_mode.get(member.id, False):
                await self._deactivate_listening_mode(member)
        self.listening_tasks[member.id] = asyncio.create_task(listening_timeout())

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
        try:
            with self._llm_stage() as perf:
                if not self.chatbot:
                    perf.fail('not_configured')
                    return
                response = await self._generate_chatbot_response(member, text)
                perf.set_text(response)
            if not response:
                return
            text_channel = self._get_text_channel()
            if not text_channel:
                return
            await text_channel.send(response)
            await self._speak_response_if_enabled(response)
        except Exception as e:
            logger.error(f"Chatbot error in listening mode: {e}")

    def _llm_stage(self):
        fallback_reason = xai_fallback_reason('MODEL_PROVIDER')
        if not self.chatbot:
            return voice_stage('llm', os.getenv('MODEL_PROVIDER', 'zhipu'), fallback_reason=fallback_reason)
        class_name = type(self.chatbot).__name__
        if class_name == 'UnavailableChatbot':
            return voice_stage('llm', 'xai', fallback_reason=fallback_reason)
        get_models = getattr(self.chatbot, '_get_models_to_try', None)
        models = get_models() if callable(get_models) else None
        model = models[0] if isinstance(models, list) and models else None
        provider = class_name.removesuffix('Chatbot').lower()
        return voice_stage('llm', provider, model, fallback_reason=fallback_reason)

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

    def _voice_tts_provider(self) -> str:
        return 'xai' if self.tts_providers.get('xai') else 'piper'

    async def _speak_response_if_enabled(self, response: str) -> None:
        tts_provider = self._voice_tts_provider()
        if not self.tts_providers.get(tts_provider) or not self.speak_tts_func:
            with voice_stage('tts', tts_provider, text=response, fallback_reason=xai_fallback_reason('TTS_PROVIDER')) as perf:
                perf.fail('not_configured')
            return
        voice_client = self.music_service.music_bot.voice_clients.get(self.guild_id)
        if not voice_client or not voice_client.is_connected():
            with voice_stage('playback', 'discord', text=response) as perf:
                perf.fail('voice_disconnected')
            return
        await self.speak_tts_func(self.guild_id, voice_client.channel.id, response, tts_provider)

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
        self._capture.clear()
        for task in list(self.listening_tasks.values()):
            if not task.done():
                try:
                    task.cancel()
                except Exception as e:
                    logger.warning(f"Error canceling task in cleanup: {e}")
        self.listening_tasks.clear()
        self.listening_mode.clear()
        self.original_volumes.clear()
        self.last_audio_timestamps.clear()
