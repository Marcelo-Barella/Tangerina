import asyncio
import logging
import os
from flask import Flask, after_this_request, jsonify, request, send_file
from features.music.music_service import MusicService
from features.music.music_bot import MusicBot
from features.tts.http_tts import cleanup_tts_file
from features.tts.xai_tts import XAI_TTS_TIMEOUT
from features.voice.openai_whisper_api import whisper_transcription_timeout
from chatbot.xai_config import XAI_PROVIDER, xai_fallback_reason
from features.voice_perf import (
    VoiceStage,
    apply_sidecar_model,
    tts_model,
    utterance_headers,
    voice_stage,
    wav_duration_ms,
    whisper_sidecar_model,
)

import requests

logger = logging.getLogger(__name__)

VOLUME_MIN = 0
VOLUME_MAX = 100
TTS_SPEAK_TIMEOUT = 30


def create_flask_app(
    bot,
    music_bot: MusicBot,
    music_service: MusicService,
    chatbot,
    speak_tts_func,
    omnivoice_enabled=False,
    tts_providers=None,
):
    tts_providers = tts_providers or {}
    flask_app = Flask(__name__)
    bot_loop = None

    def require_bot_ready(f):
        def wrapper(*args, **kwargs):
            if not bot.is_ready() or not bot_loop:
                return jsonify({'error': 'Bot is not ready yet'}), 503
            return f(*args, **kwargs)
        wrapper.__name__ = f.__name__
        return wrapper

    def parse_guild_id(request_data):
        try:
            return int(request_data.get('guild_id'))
        except (ValueError, TypeError):
            return None

    def parse_guild_channel_ids(request_data, require_channel=True):
        try:
            guild_id = int(request_data.get('guild_id'))
            channel_id = int(request_data.get('channel_id')) if require_channel else None
            return guild_id, channel_id
        except (ValueError, TypeError):
            return None, None

    def run_async(coro, timeout=10):
        future = asyncio.run_coroutine_threadsafe(coro, bot_loop)
        return future.result(timeout=timeout)

    def _run_tts_speak(timeout, timeout_error=None, provider=None):
        request_data = request.get_json() or {}
        guild_id, channel_id = parse_guild_channel_ids(request_data)
        if guild_id is None or channel_id is None:
            return jsonify({'error': 'guild_id and channel_id must be integers'}), 400

        text = request_data.get('text')
        if not text:
            return jsonify({'error': 'text is required'}), 400

        try:
            tts_response = run_async(
                speak_tts_func(guild_id, channel_id, text, provider),
                timeout=timeout,
            )
        except TimeoutError:
            return jsonify({
                'success': False,
                'error': timeout_error or 'TTS request timed out',
            }), 504
        return jsonify(tts_response), 200 if tts_response.get('success') else 500

    @flask_app.route('/health', methods=['GET'])
    def health():
        return jsonify({'status': 'ok', 'bot_ready': bot.is_ready()}), 200

    @flask_app.route('/enter-channel', methods=['POST'])
    @require_bot_ready
    def enter_channel():
        request_data = request.get_json() or {}
        guild_id, channel_id = parse_guild_channel_ids(request_data)
        if guild_id is None or channel_id is None:
            return jsonify({'error': 'guild_id and channel_id must be integers'}), 400

        try:
            voice_client = run_async(music_bot.join_voice_channel(guild_id, channel_id))
            if voice_client:
                return jsonify({
                    'success': True,
                    'guild_id': guild_id,
                    'channel_id': channel_id,
                    'channel_name': voice_client.channel.name if voice_client.channel else None
                }), 200
            return jsonify({'error': 'Failed to join voice channel'}), 500
        except RuntimeError as runtime_error:
            if 'PyNaCl' in str(runtime_error):
                return jsonify({'error': str(runtime_error), 'solution': 'pip install PyNaCl'}), 500
            raise

    @flask_app.route('/leave-channel', methods=['POST'])
    @require_bot_ready
    def leave_channel():
        request_data = request.get_json() or {}
        guild_id = parse_guild_id(request_data)
        if guild_id is None:
            return jsonify({'error': 'guild_id must be an integer'}), 400

        leave_response = run_async(music_service.leave_music(guild_id))
        if leave_response.get('success'):
            return jsonify({'success': True, 'guild_id': guild_id}), 200
        return jsonify({'error': 'Bot was not in a voice channel'}), 404

    @flask_app.route('/user/voice-channel', methods=['GET'])
    @require_bot_ready
    def user_voice_channel():
        try:
            guild_id = int(request.args.get('guild_id'))
            user_id = int(request.args.get('user_id'))
        except (ValueError, TypeError):
            return jsonify({'error': 'guild_id and user_id must be integers'}), 400

        channel_response = run_async(music_service.get_user_voice_channel(guild_id, user_id))
        status_code = 200 if channel_response.get('success') else (404 if 'not found' in channel_response.get('error', '').lower() else 500)
        return jsonify(channel_response), status_code

    @flask_app.route('/music/play', methods=['POST'])
    @require_bot_ready
    def music_play():
        request_data = request.get_json() or {}
        guild_id, channel_id = parse_guild_channel_ids(request_data)
        if guild_id is None or channel_id is None:
            return jsonify({'error': 'guild_id and channel_id must be integers'}), 400

        query = request_data.get('query')
        if not query:
            return jsonify({'error': 'query is required'}), 400

        play_response = run_async(music_service.play_music(guild_id, channel_id, query), timeout=30)
        return jsonify(play_response), 200 if play_response.get('success') else 500

    @flask_app.route('/music/stop', methods=['POST'])
    @require_bot_ready
    def music_stop():
        request_data = request.get_json() or {}
        guild_id = parse_guild_id(request_data)
        if guild_id is None:
            return jsonify({'error': 'guild_id must be an integer'}), 400

        stop_response = run_async(music_service.stop_music(guild_id))
        return jsonify(stop_response), 200 if stop_response.get('success') else 404

    @flask_app.route('/music/skip', methods=['POST'])
    @require_bot_ready
    def music_skip():
        request_data = request.get_json() or {}
        guild_id = parse_guild_id(request_data)
        if guild_id is None:
            return jsonify({'error': 'guild_id must be an integer'}), 400

        skip_response = run_async(music_service.skip_music(guild_id))
        return jsonify(skip_response), 200 if skip_response.get('success') else 404

    @flask_app.route('/music/pause', methods=['POST'])
    @require_bot_ready
    def music_pause():
        request_data = request.get_json() or {}
        guild_id = parse_guild_id(request_data)
        if guild_id is None:
            return jsonify({'error': 'guild_id must be an integer'}), 400

        pause_response = run_async(music_service.pause_music(guild_id))
        return jsonify(pause_response), 200 if pause_response.get('success') else 404

    @flask_app.route('/music/resume', methods=['POST'])
    @require_bot_ready
    def music_resume():
        request_data = request.get_json() or {}
        guild_id = parse_guild_id(request_data)
        if guild_id is None:
            return jsonify({'error': 'guild_id must be an integer'}), 400

        resume_response = run_async(music_service.resume_music(guild_id))
        return jsonify(resume_response), 200 if resume_response.get('success') else 404

    @flask_app.route('/music/volume', methods=['POST'])
    @require_bot_ready
    def music_volume():
        request_data = request.get_json() or {}
        try:
            guild_id = int(request_data.get('guild_id'))
            volume = int(request_data.get('volume'))
            if not VOLUME_MIN <= volume <= VOLUME_MAX:
                return jsonify({'error': 'volume must be between 0 and 100'}), 400
        except (ValueError, TypeError):
            return jsonify({'error': 'guild_id and volume must be integers'}), 400

        volume_response = run_async(music_service.set_volume(guild_id, volume))
        return jsonify(volume_response), 200 if volume_response.get('success') else 404

    @flask_app.route('/music/queue', methods=['GET'])
    @require_bot_ready
    def music_queue():
        try:
            guild_id = int(request.args.get('guild_id'))
        except (ValueError, TypeError):
            return jsonify({'error': 'guild_id must be an integer'}), 400

        queue_response = run_async(music_service.get_queue(guild_id))
        return jsonify(queue_response), 200

    @flask_app.route('/music/spotify/play', methods=['POST'])
    @require_bot_ready
    def music_spotify_play():
        request_data = request.get_json() or {}
        guild_id, channel_id = parse_guild_channel_ids(request_data)
        if guild_id is None or channel_id is None:
            return jsonify({'error': 'guild_id and channel_id must be integers'}), 400

        spotify_uri = request_data.get('spotify_uri')
        if not spotify_uri:
            return jsonify({'error': 'spotify_uri is required'}), 400

        spotify_response = run_async(music_service.play_spotify_music(guild_id, channel_id, spotify_uri), timeout=60)
        return jsonify(spotify_response), 200 if spotify_response.get('success') else 500

    @flask_app.route('/music/leave', methods=['POST'])
    @require_bot_ready
    def music_leave():
        request_data = request.get_json() or {}
        guild_id = parse_guild_id(request_data)
        if guild_id is None:
            return jsonify({'error': 'guild_id must be an integer'}), 400

        leave_response = run_async(music_service.leave_music(guild_id))
        return jsonify(leave_response), 200 if leave_response.get('success') else 404

    def _tts_speak_timeout():
        if os.getenv('TTS_PROVIDER', 'elevenlabs') == 'omnivoice':
            return int(os.getenv('OMNIVOICE_TIMEOUT', '90'))
        if getattr(tts_providers.get(XAI_PROVIDER), 'fallback_client', None) is not None:
            return TTS_SPEAK_TIMEOUT + XAI_TTS_TIMEOUT
        return TTS_SPEAK_TIMEOUT

    @flask_app.route('/tts/speak', methods=['POST'])
    @require_bot_ready
    def tts_speak():
        return _run_tts_speak(_tts_speak_timeout())

    @flask_app.route('/tts/piper/speak', methods=['POST'])
    @require_bot_ready
    def tts_piper_speak():
        return _run_tts_speak(30, provider='piper')

    @flask_app.route('/tts/omnivoice/speak', methods=['POST'])
    @require_bot_ready
    def tts_omnivoice_speak():
        if not omnivoice_enabled:
            return jsonify({'error': 'OmniVoice TTS route not configured'}), 503
        omnivoice_timeout = int(os.getenv('OMNIVOICE_TIMEOUT', '90'))
        return _run_tts_speak(
            omnivoice_timeout + 30,
            'OmniVoice TTS request timed out',
            provider='omnivoice',
        )

    @flask_app.route('/tts/preview', methods=['POST'])
    def tts_preview():
        request_data = request.get_json() or {}
        text = request_data.get('text')
        if not text:
            return jsonify({'error': 'text is required'}), 400

        provider = (request_data.get('provider') or 'piper').lower()
        if provider in ('elevenlabs', 'xai'):
            return jsonify({'error': f'{provider} preview is not supported'}), 400
        if provider not in tts_providers or not tts_providers[provider]:
            return jsonify({'error': f'TTS provider {provider!r} is not configured'}), 503

        tts_client = tts_providers[provider]
        output_path = None
        try:
            fallback_reason = xai_fallback_reason('TTS_PROVIDER') if provider == 'piper' else None
            with voice_stage('tts', provider, tts_model(provider, tts_client), text=text, fallback_reason=fallback_reason) as perf:
                output_path = tts_client.generate_speech(text)
                perf.audio_out_ms = wav_duration_ms(output_path)
        except Exception as preview_error:
            logger.error("TTS preview failed for provider %s: %s", provider, preview_error)
            return jsonify({'error': str(preview_error)}), 500

        @after_this_request
        def _remove_preview_file(response):
            if output_path:
                cleanup_tts_file(output_path)
            return response

        return send_file(
            output_path,
            mimetype='audio/wav',
            as_attachment=False,
            download_name='preview.wav',
        )

    @flask_app.route('/stt/transcribe', methods=['POST'])
    def stt_transcribe():
        uploaded = request.files.get('file')
        if uploaded is None:
            return jsonify({'error': 'file is required'}), 400

        whisper_api_url = os.getenv('WHISPER_API_URL', 'http://whisper-asr:5002').rstrip('/')
        prompt = (request.form.get('prompt') or os.getenv('WHISPER_INITIAL_PROMPT') or '').strip()

        perf = VoiceStage('stt', 'sidecar', whisper_sidecar_model(), audio_in_ms=wav_duration_ms(uploaded.stream))

        try:
            files = {'file': (uploaded.filename or 'audio.wav', uploaded.stream, uploaded.mimetype or 'audio/wav')}
            data = {'prompt': prompt} if prompt else None
            response = requests.post(
                f'{whisper_api_url}/transcribe',
                files=files,
                data=data,
                headers=utterance_headers(perf.utterance_id),
                timeout=whisper_transcription_timeout(),
            )
        except requests.exceptions.Timeout:
            perf.finish('timeout')
            return jsonify({'error': 'Whisper transcription timed out'}), 504
        except requests.exceptions.RequestException as request_error:
            logger.error('Whisper sidecar proxy error: %s', request_error)
            perf.finish(request_error)
            return jsonify({'error': str(request_error)}), 502

        apply_sidecar_model(perf, response.headers)
        if response.status_code != 200:
            perf.finish(f'http_{response.status_code}')
            try:
                error_body = response.json()
            except ValueError:
                error_body = {'error': response.text[:200]}
            return jsonify(error_body), response.status_code

        try:
            payload = response.json()
        except ValueError:
            perf.finish('invalid_json')
            return jsonify({'error': 'Invalid JSON from Whisper sidecar'}), 502
        text = payload.get('text', '').strip()
        perf.set_text(text)
        perf.finish()
        return jsonify({'text': text}), 200

    @flask_app.route('/chatbot/message', methods=['POST'])
    @require_bot_ready
    def chatbot_message():
        if not chatbot:
            return jsonify({'error': 'Chatbot not configured'}), 503

        request_data = request.get_json() or {}
        message = request_data.get('message')
        if not message:
            return jsonify({'error': 'message is required'}), 400

        context = request_data.get('context', [])
        try:
            chatbot_response = run_async(chatbot.generate_response(message, context), timeout=30)
            return jsonify({'success': True, 'response': chatbot_response}), 200
        except Exception as chatbot_error:
            logger.error(f"Chatbot error: {chatbot_error}")
            return jsonify({'error': 'Chatbot processing failed'}), 500

    def set_bot_loop(loop):
        nonlocal bot_loop
        bot_loop = loop

    return flask_app, set_bot_loop
