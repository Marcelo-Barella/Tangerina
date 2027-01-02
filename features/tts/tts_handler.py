import asyncio
import logging
import subprocess
import tempfile
import time
from functools import partial
from typing import Optional, Dict, Any
import discord

from chatbot.provider_errors import ProviderError
from chatbot.xai_config import XAI_PROVIDER, xai_fallback_reason
from features.tts.http_tts import cleanup_tts_file
from features.music.music_bot import stop_playback
from features.voice_perf import (
    VoiceStage,
    record_provider_fallback,
    tts_model,
    voice_stage,
    wav_duration_ms,
)

logger = logging.getLogger(__name__)

ELEVEN_CLEANUP_DELAY = 20
ELEVEN_BYTES_PER_MS = 16
MIXED_AUDIO_DELAY = 0.3
MUSIC_VOLUME_REDUCED = 0.2
ELEVEN_MIXED_VOLUME = 0.5

HTTP_TTS_PROVIDERS = {
    'piper': {'label': 'Piper', 'cleanup_delay': 5, 'mixed_volume': 0.2},
    'omnivoice': {'label': 'OmniVoice', 'cleanup_delay': 10, 'mixed_volume': 0.2},
    'xai': {'label': 'xAI', 'cleanup_delay': 5, 'mixed_volume': 0.2},
}


class MixedAudioSource(discord.AudioSource):
    FRAME_SIZE = 3840
    
    def __init__(self, music_url: str, tts_file: str, music_volume: float = 0.2):
        self.music_url = music_url
        self.tts_file = tts_file
        self.music_volume = music_volume
        self.process = None
        
        filter_complex = f'[0:a]aformat=sample_rates=48000:channel_layouts=stereo,volume={music_volume}[a0];[1:a]aformat=sample_rates=48000:channel_layouts=stereo,volume=1.0[a1];[a0][a1]amix=inputs=2:duration=longest:dropout_transition=0:normalize=0'
        
        cmd = [
            'ffmpeg',
            '-reconnect', '1',
            '-reconnect_streamed', '1',
            '-reconnect_delay_max', '5',
            '-i', music_url,
            '-i', tts_file,
            '-filter_complex', filter_complex,
            '-f', 's16le',
            '-ar', '48000',
            '-ac', '2',
            '-loglevel', 'warning',
            '-'
        ]
        
        try:
            self.process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE
            )
            time.sleep(0.2)
            if self.process.poll() is not None:
                stderr_output = self.process.stderr.read().decode('utf-8', errors='ignore') if self.process.stderr else ''
                logger.error(f"MixedAudioSource FFmpeg process died immediately: {stderr_output}")
                raise Exception(f"FFmpeg process died immediately with return code {self.process.returncode}: {stderr_output[:500]}")
            logger.info(f"MixedAudioSource FFmpeg process started successfully (PID: {self.process.pid}, music_url: {music_url[:80]}...)")
        except Exception as e:
            logger.error(f"Error starting FFmpeg process for audio mixing: {e}")
            raise
    
    def read(self):
        if self.process is None:
            return b''
        
        try:
            ret = self.process.stdout.read(self.FRAME_SIZE)
            if len(ret) != self.FRAME_SIZE:
                return b''
            return ret
        except Exception as e:
            logger.error(f"Error reading from FFmpeg process: {e}")
            return b''
    
    def cleanup(self):
        if self.process:
            try:
                self.process.terminate()
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
            except Exception as e:
                logger.error(f"Error cleaning up FFmpeg process: {e}")
                try:
                    self.process.kill()
                except Exception:
                    pass
            self.process = None


async def _get_fresh_music_url(guild_id: int, current_song: dict, fallback_url: str, ytdl) -> str:
    try:
        loop = asyncio.get_running_loop()
        song_url = current_song.get('url') or current_song.get('webpage_url', '')
        if song_url:
            fresh_song_data = await loop.run_in_executor(None, lambda: ytdl.extract_info(song_url, download=False))
            if fresh_song_data:
                if 'entries' in fresh_song_data and fresh_song_data['entries']:
                    fresh_song_data = fresh_song_data['entries'][0]
                if fresh_song_data.get('url'):
                    return fresh_song_data['url']
    except Exception as e:
        logger.warning(f"Failed to get fresh streaming URL for mixing, using existing: {e}")
    return fallback_url


def _reduce_music_volume_for_tts(guild_id: int, music_bot) -> Optional[float]:
    if guild_id not in music_bot.voice_clients:
        return None
    
    voice_client = music_bot.voice_clients[guild_id]
    if not voice_client.is_connected() or not voice_client.is_playing():
        return None
    
    if not voice_client.source or not isinstance(voice_client.source, discord.PCMVolumeTransformer):
        return None
    
    original_volume = voice_client.source.volume
    music_bot.original_volumes[guild_id] = original_volume
    voice_client.source.volume = MUSIC_VOLUME_REDUCED
    
    return original_volume


def _restore_music_volume(guild_id: int, original_volume: Optional[float], music_bot) -> None:
    if guild_id in music_bot.original_volumes:
        volume_to_restore = music_bot.original_volumes.pop(guild_id)
    elif original_volume is not None:
        volume_to_restore = original_volume
    else:
        return
    
    if guild_id not in music_bot.voice_clients:
        return
    
    voice_client = music_bot.voice_clients[guild_id]
    if not voice_client.is_connected():
        return
    
    if voice_client.source and isinstance(voice_client.source, discord.PCMVolumeTransformer):
        voice_client.source.volume = volume_to_restore


async def _resume_music_after_tts(guild_id: int, current_song: dict, voice_client, music_bot, YTDLSource):
    try:
        player = await YTDLSource.from_url(current_song.get('url'), stream=True)
        loop = music_bot.main_loop or asyncio.get_running_loop()
        voice_client.play(
            player,
            after=lambda e: loop.call_soon_threadsafe(asyncio.create_task, music_bot.play_next(guild_id)),
        )
    except Exception as e:
        logger.error(f"Failed to resume music after TTS: {e}")


async def _play_tts_with_mixing(
    guild_id: int,
    voice_client,
    music_source_info: Dict[str, Any],
    tts_file: str,
    current_song: Optional[dict],
    music_bot,
    ytdl,
    YTDLSource,
    music_volume: float,
    cleanup_callback
):
    music_url = await _get_fresh_music_url(guild_id, current_song, music_source_info['url'], ytdl) if current_song else music_source_info['url']
    
    mixed_source = MixedAudioSource(music_url, tts_file, music_volume=music_volume)

    def mixed_after_play(error):
        mixed_source.cleanup()
        cleanup_callback(error)
        if current_song:
            loop = music_bot.main_loop or asyncio.get_running_loop()
            loop.call_soon_threadsafe(asyncio.create_task, _resume_music_after_tts(guild_id, current_song, voice_client, music_bot, YTDLSource))

    stop_playback(voice_client)
    await asyncio.sleep(MIXED_AUDIO_DELAY)

    try:
        logger.info(f"Playing mixed source (music + TTS) for guild {guild_id}, music_url: {music_url[:80]}...")
        voice_client.play(mixed_source, after=mixed_after_play)
        logger.info(f"Mixed source playback started, is_playing: {voice_client.is_playing()}")
    except Exception as e:
        logger.error(f"Failed to play mixed source: {e}")
        mixed_source.cleanup()
        raise


async def _timed_tts(provider: str, model: Optional[str], text: str, generate):
    fallback_reason = xai_fallback_reason('TTS_PROVIDER') if provider == 'piper' else None
    with voice_stage('tts', provider, model, text=text, fallback_reason=fallback_reason) as perf:
        audio = await generate
        perf.audio_out_ms = len(audio) // ELEVEN_BYTES_PER_MS if isinstance(audio, bytes) else wav_duration_ms(audio)
    playback = VoiceStage('playback', 'discord', audio_in_ms=perf.audio_out_ms, text=text)
    playback.utterance_id = perf.utterance_id
    return audio, playback


def _generate_http_speech(provider: str, client: Any, text: str, used: Dict[str, str]) -> str:
    used['provider'] = provider
    try:
        return client.generate_speech(text)
    except ProviderError as error:
        fallback_client = getattr(client, 'fallback_client', None) if provider == XAI_PROVIDER else None
        if fallback_client is None:
            raise
        logger.warning(f"xAI TTS error ({error.reason}), falling back to Piper: {error}")
        record_provider_fallback('piper', tts_model('piper', fallback_client), error.reason)
    used['provider'] = 'piper'
    return fallback_client.generate_speech(text)


def _log_unconfigured_tts(provider: str, model: Optional[str], text: str, error: str) -> None:
    fallback_reason = xai_fallback_reason('TTS_PROVIDER') if provider == 'piper' else None
    VoiceStage('tts', provider, model, text=text, fallback_reason=fallback_reason).finish(error)


async def speak_tts_unified(
    guild_id: int,
    channel_id: int,
    text: str,
    tts_provider: str,
    tts_providers: dict,
    tts_generate,
    set_eleven_api_key,
    ELEVEN_API_KEY,
    ELEVEN_VOICE_ID,
    ELEVEN_MODEL,
    ELEVEN_OUTPUT_FORMAT,
    music_bot,
    _resolve_voice_channel,
    ytdl,
    YTDLSource
) -> Dict[str, Any]:
    http_provider = HTTP_TTS_PROVIDERS.get(tts_provider)
    provider_label = http_provider['label'] if http_provider else 'ElevenLabs'

    if http_provider:
        if tts_provider not in tts_providers or not tts_providers[tts_provider]:
            _log_unconfigured_tts(tts_provider, tts_model(tts_provider, None), text, 'not_configured')
            return {'success': False, 'error': f'{provider_label} TTS not configured'}

        tts_client = tts_providers[tts_provider]
        used: Dict[str, str] = {}
        audio_file, playback = await _timed_tts(
            tts_provider,
            tts_model(tts_provider, tts_client),
            text,
            asyncio.to_thread(_generate_http_speech, tts_provider, tts_client, text, used),
        )
        http_provider = HTTP_TTS_PROVIDERS[used['provider']]
        provider_label = http_provider['label']
        cleanup_delay = http_provider['cleanup_delay']
        mixed_volume = http_provider['mixed_volume']
        use_ffmpeg_direct = True
    else:
        if tts_generate is None or not ELEVEN_API_KEY:
            _log_unconfigured_tts('elevenlabs', ELEVEN_MODEL, text, 'missing_dependency' if ELEVEN_API_KEY else 'missing_key')
            return {'success': False, 'error': 'TTS unavailable: missing dependency or ELEVEN_API_KEY'}
        
        if set_eleven_api_key:
            set_eleven_api_key(ELEVEN_API_KEY)
        
        audio_bytes, playback = await _timed_tts('elevenlabs', ELEVEN_MODEL, text, asyncio.to_thread(
            tts_generate,
            text=text,
            voice=ELEVEN_VOICE_ID,
            model=ELEVEN_MODEL,
            output_format=ELEVEN_OUTPUT_FORMAT,
        ))
        
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp_fp:
            tmp_fp.write(audio_bytes)
            audio_file = tmp_fp.name
        
        cleanup_delay = ELEVEN_CLEANUP_DELAY
        mixed_volume = ELEVEN_MIXED_VOLUME
        use_ffmpeg_direct = False

    try:
        resolved_channel_id, error = await _resolve_voice_channel(guild_id, channel_id)
    except Exception as e:
        playback.finish(e)
        raise
    if error:
        playback.finish('channel_unavailable')
        if http_provider:
            cleanup_tts_file(audio_file)
        return {'success': False, 'error': error}
    
    try:
        voice_client = await music_bot.join_voice_channel(guild_id, resolved_channel_id)
    except Exception as e:
        playback.finish(e)
        raise
    if not voice_client:
        playback.finish('join_failed')
        if http_provider:
            cleanup_tts_file(audio_file)
        return {'success': False, 'error': 'Failed to join voice channel'}

    music_source_info = music_bot.get_current_music_source(guild_id)
    was_playing = music_source_info is not None
    original_volume = None
    use_mixing = False
    current_song = music_bot.current_songs.get(guild_id) if was_playing else None
    mixing_music_stopped = False

    if was_playing:
        original_volume = _reduce_music_volume_for_tts(guild_id, music_bot)
        if original_volume is not None and music_source_info and music_source_info.get('url'):
            use_mixing = True

    try:
        loop = music_bot.main_loop or asyncio.get_running_loop()

        async def cleanup_tts(resume_music: bool = False):
            await asyncio.sleep(cleanup_delay)
            cleanup_tts_file(audio_file)
            if was_playing:
                _restore_music_volume(guild_id, original_volume, music_bot)
            if resume_music and current_song:
                await _resume_music_after_tts(guild_id, current_song, voice_client, music_bot, YTDLSource)

        def after_play(_error, resume_music: bool = False):
            loop.call_soon_threadsafe(asyncio.create_task, cleanup_tts(resume_music))

        if use_mixing and music_source_info:
            try:
                await _play_tts_with_mixing(
                    guild_id,
                    voice_client,
                    music_source_info,
                    audio_file,
                    current_song,
                    music_bot,
                    ytdl,
                    YTDLSource,
                    mixed_volume,
                    after_play
                )
                playback.finish()
                return {'success': True, 'message': f'Speaking with {provider_label} and music...'}
            except Exception as e:
                logger.warning(f"Failed to create mixed audio source, falling back to pause/resume: {e}")
                mixing_music_stopped = True
                playback.mark_fallback('mixing_failed')

        if was_playing and not mixing_music_stopped:
            voice_client.pause()
        
        if use_ffmpeg_direct:
            player = discord.FFmpegPCMAudio(audio_file, options='-vn')
        else:
            player = discord.PCMVolumeTransformer(discord.FFmpegPCMAudio(audio_file, options='-vn'), volume=1.0)
        
        voice_client.play(
            player,
            after=partial(after_play, resume_music=mixing_music_stopped),
        )
        playback.finish()
        return {'success': True, 'message': f'Speaking with {provider_label}...'}
    except Exception as e:
        logger.error(f"Error playing TTS: {e}")
        playback.finish(e)
        if was_playing:
            _restore_music_volume(guild_id, original_volume, music_bot)
        if was_playing and mixing_music_stopped and current_song:
            loop = music_bot.main_loop or asyncio.get_running_loop()
            loop.create_task(_resume_music_after_tts(guild_id, current_song, voice_client, music_bot, YTDLSource))
        elif was_playing and voice_client.is_paused():
            voice_client.resume()
        return {'success': False, 'error': f'Failed to play TTS: {str(e)}'}
