#!/usr/bin/env python3
import math
import os
import struct
import tempfile
import logging
import threading
import wave

from flask import Flask, jsonify, request

from features.voice.openai_whisper_api import (
    DEFAULT_WHISPER_LANGUAGE,
    TRANSCRIPTION_TIMEOUT,
    WHISPER_API_MODEL,
    build_openai_whisper_client,
    transcribe_openai_whisper,
)
from features.voice.whisper_stt import (
    filter_transcript,
    log_clip_metrics,
    select_whisper_prompt,
    wav_duration_seconds,
)
from features.voice_perf import (
    SIDECAR_MODEL_HEADER,
    UTTERANCE_ID_HEADER,
    sidecar_model_header,
    utterance_scope,
    voice_stage,
)

try:
    import whisper
except ImportError:
    whisper = None

app = Flask(__name__)
logger = logging.getLogger(__name__)

OPENAI_API_KEY = (os.getenv("OPENAI_API_KEY") or "").strip()
FORCE_LOCAL_WHISPER = (os.getenv("WHISPER_PROVIDER") or "").strip().lower() in ("xai", "grok")
WHISPER_MODEL_NAME = os.getenv("WHISPER_MODEL", "base")
WHISPER_LANGUAGE = os.getenv("WHISPER_LANGUAGE", DEFAULT_WHISPER_LANGUAGE)
WHISPER_PORT = int(os.getenv("WHISPER_PORT", "5002"))
WHISPER_INITIAL_PROMPT = os.getenv(
    "WHISPER_INITIAL_PROMPT",
    (
        "Transcreva em português brasileiro. Comandos de voz para o assistente musical Tangerina: "
        "toca a música, para a música, pula a música, pausa a música, continua a música, "
        "fila de música, volume, tangerina."
    ),
)

_openai_client = None
_local_model = None
_transcribe_lock = threading.Lock()


def _pcm_rms(pcm, sample_width):
    if sample_width != 2:
        return None
    count = len(pcm) // 2
    if not count:
        return 0
    samples = struct.unpack(f"<{count}h", pcm[: count * 2])
    return math.isqrt(sum(sample * sample for sample in samples) // count)


def _use_openai_api() -> bool:
    return bool(OPENAI_API_KEY) and not FORCE_LOCAL_WHISPER


def _get_openai_client():
    global _openai_client
    if _openai_client is None:
        _openai_client = build_openai_whisper_client(OPENAI_API_KEY, timeout=TRANSCRIPTION_TIMEOUT)
    return _openai_client


def _load_local_model():
    global _local_model
    if _local_model is None:
        if whisper is None:
            raise RuntimeError("openai-whisper package not available")
        _local_model = whisper.load_model(WHISPER_MODEL_NAME)
    return _local_model


def _transcribe_local(tmp_path: str, language: str | None, prompt: str) -> str:
    transcribe_kwargs = {}
    if language:
        transcribe_kwargs["language"] = language
    if prompt:
        transcribe_kwargs["initial_prompt"] = prompt
    result = _load_local_model().transcribe(tmp_path, **transcribe_kwargs)
    return result.get("text", "").strip()


def _inference_model() -> str:
    return WHISPER_API_MODEL if _use_openai_api() else WHISPER_MODEL_NAME


@app.after_request
def _report_model(response):
    response.headers[SIDECAR_MODEL_HEADER] = sidecar_model_header(_inference_model())
    return response


def _inference_stage(duration_sec: float):
    use_api = _use_openai_api()
    return voice_stage(
        "stt",
        "openai-api" if use_api else "local",
        _inference_model(),
        audio_in_ms=round(duration_sec * 1000),
        fallback_reason=None if use_api or FORCE_LOCAL_WHISPER else "missing_key",
        component="whisper-sidecar",
    )


@app.route("/health", methods=["GET"])
def health():
    if _use_openai_api():
        return jsonify({"status": "ok", "provider": "openai-api"}), 200
    if whisper is None:
        return jsonify({"status": "error", "error": "No transcription backend available"}), 503
    return jsonify({"status": "ok", "provider": "local"}), 200


@app.route("/transcribe", methods=["POST"])
def transcribe():
    uploaded = request.files.get("file")
    if uploaded is None:
        return jsonify({"error": "Missing 'file' upload"}), 400

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            uploaded.save(tmp.name)
            tmp_path = tmp.name

        language_param = WHISPER_LANGUAGE if WHISPER_LANGUAGE else None
        requested_prompt = (request.form.get("prompt") or "").strip()
        duration_sec = 0.0
        try:
            with open(tmp_path, "rb") as wav_file:
                duration_sec = wav_duration_seconds(wav_file)
        except Exception:
            duration_sec = 0.0
        if requested_prompt:
            prompt = requested_prompt
            full_prompt = requested_prompt
        else:
            full_prompt = (WHISPER_INITIAL_PROMPT or "").strip()
            prompt = select_whisper_prompt(full_prompt, duration_sec)
        try:
            with wave.open(tmp_path, "rb") as wav_file:
                pcm = wav_file.readframes(wav_file.getnframes())
                rms = _pcm_rms(pcm, wav_file.getsampwidth())
            log_clip_metrics(
                {
                    "duration_sec": duration_sec,
                    "rms": rms,
                    "wav_bytes": os.path.getsize(tmp_path),
                    "pcm_bytes": len(pcm),
                }
            )
        except Exception as metric_error:
            logger.debug("Could not log sidecar clip metrics: %s", metric_error)
        with _transcribe_lock, utterance_scope(request.headers.get(UTTERANCE_ID_HEADER)), _inference_stage(duration_sec) as perf:
            if _use_openai_api():
                with open(tmp_path, "rb") as audio_file:
                    text_response = transcribe_openai_whisper(
                        _get_openai_client(),
                        audio_file,
                        language=language_param,
                        prompt=prompt or None,
                    )
            else:
                text_response = _transcribe_local(tmp_path, language_param, prompt)
            perf.set_text(text_response)
        text_response = filter_transcript(text_response, full_prompt) or ""
        logger.info(f"Transcribe response: {text_response}")
        return jsonify({"text": text_response}), 200
    except Exception as exc:
        logger.error(f"Error transcribing audio: {exc}")
        return jsonify({"error": str(exc)}), 500
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


if __name__ == "__main__":
    if _use_openai_api():
        logger.info("Whisper sidecar using OpenAI Whisper API (whisper-1)")
    elif FORCE_LOCAL_WHISPER:
        logger.info("WHISPER_PROVIDER is xAI; using local openai-whisper model %s", WHISPER_MODEL_NAME)
    else:
        logger.warning(
            "OPENAI_API_KEY not set; falling back to local openai-whisper model %s",
            WHISPER_MODEL_NAME,
        )
    app.run(host="0.0.0.0", port=WHISPER_PORT, debug=False)
