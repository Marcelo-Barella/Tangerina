#!/usr/bin/env python3
import logging
import os
import re
import subprocess
import sys
import tempfile
import time
import uuid
import wave
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from flask import Flask, Response, after_this_request, jsonify, request, send_file

from sanitize_text import sanitize_text, unlink_temp

app = Flask(__name__)

PIPER_BIN = os.getenv("PIPER_BIN", "/usr/local/bin/piper")
PIPER_MODEL_PATH = os.getenv("PIPER_MODEL_PATH", "/app/models/pt_BR-faber-medium.onnx")

perf_logger = logging.getLogger("voice_perf")
perf_logger.setLevel(logging.INFO)


def _wav_duration_ms(path: str) -> str:
    try:
        with wave.open(path, "rb") as wav_file:
            return str(round(wav_file.getnframes() * 1000 / wav_file.getframerate()))
    except Exception:
        return "none"


def _model_name() -> str:
    return re.sub(r"[^A-Za-z0-9._:/,+-]", "_", Path(PIPER_MODEL_PATH).stem)[:64]


@app.after_request
def _report_model(response: Response) -> Response:
    response.headers["X-Voice-Model"] = _model_name()
    return response


def _log_perf(text: str, started_at: float, audio_path: Optional[str] = None, error: Optional[str] = None) -> None:
    utterance_id = request.headers.get("X-Utterance-Id", "")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", utterance_id):
        utterance_id = uuid.uuid4().hex[:12]
    model = _model_name()
    latency_ms = round((time.perf_counter() - started_at) * 1000)
    audio_out_ms = _wav_duration_ms(audio_path) if audio_path else "none"
    line = (
        f"[voice-perf] utterance_id={utterance_id} stage=tts component=piper-sidecar provider=piper "
        f"model={model} audio_in_ms=none audio_out_ms={audio_out_ms} latency_ms={latency_ms} "
        f"text_len={len(text)} fallback=false fallback_reason=none error={error or 'none'} "
        f"ok={'false' if error else 'true'}"
    )
    if perf_logger.hasHandlers():
        perf_logger.info(line)
    else:
        print(line, file=sys.stderr, flush=True)


@app.route("/health", methods=["GET"])
def health() -> Tuple[Response, int]:
    return jsonify({"status": "ok"}), 200

@app.route("/tts", methods=["POST"])
def tts() -> Tuple[Response, int] | Response:
    payload: Dict[str, Any] | None = request.get_json(silent=True)
    if not payload:
        return jsonify({"error": "Missing JSON body"}), 400
    if "text" not in payload:
        return jsonify({"error": "Missing 'text' field"}), 400
    
    text = payload["text"]
    if not isinstance(text, str) or not text.strip():
        return jsonify({"error": "Text must be a non-empty string"}), 400
    
    text = sanitize_text(text)
    
    if not text:
        return jsonify({"error": "Text contains only unsupported characters"}), 400
    
    if not os.path.exists(PIPER_MODEL_PATH):
        error_msg = f"Model file not found at {PIPER_MODEL_PATH}. Please ensure the model file is downloaded to the Docker volume."
        _log_perf(text, time.perf_counter(), error="model_not_found")
        return jsonify({"error": error_msg}), 500
    
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
        output_path = tmp_file.name
    
    started_at = time.perf_counter()
    try:
        cmd = [
            PIPER_BIN,
            "--model", PIPER_MODEL_PATH,
            "--output_file", output_path
        ]
        
        espeak_data = os.getenv("ESPEAK_DATA")
        if espeak_data:
            cmd.extend(["--espeak_data", espeak_data])
        
        process = subprocess.run(
            cmd,
            input=text,
            text=True,
            capture_output=True,
            timeout=30
        )
        
        if process.returncode != 0:
            error_msg = (process.stderr or "").strip() or "piper failed"
            _log_perf(text, started_at, error=f"exit_{process.returncode}")
            unlink_temp(output_path)
            return jsonify({"error": error_msg}), 500

        if not os.path.exists(output_path):
            unlink_temp(output_path)
            _log_perf(text, started_at, error="no_audio")
            return jsonify({"error": "Audio file not generated"}), 500

        @after_this_request
        def _remove_temp_file(response):
            unlink_temp(output_path)
            return response
        
        response = send_file(
            output_path,
            mimetype="audio/wav",
            as_attachment=True,
            download_name="output.wav"
        )
        _log_perf(text, started_at, audio_path=output_path)
        return response
    except subprocess.TimeoutExpired:
        _log_perf(text, started_at, error="timeout")
        unlink_temp(output_path)
        return jsonify({"error": "TTS generation timed out"}), 504
    except Exception as exc:
        _log_perf(text, started_at, error=type(exc).__name__)
        unlink_temp(output_path)
        return jsonify({"error": str(exc)}), 500

if __name__ == "__main__":
    if not os.path.exists(PIPER_BIN):
        print(f"Error: Piper binary not found at {PIPER_BIN}", file=sys.stderr)
        sys.exit(1)
    
    model_dir = os.path.dirname(PIPER_MODEL_PATH)
    if not os.path.exists(model_dir):
        print(f"Warning: Model directory does not exist: {model_dir}", file=sys.stderr)
        print(f"Creating model directory: {model_dir}", file=sys.stderr)
        os.makedirs(model_dir, exist_ok=True)
    
    if not os.path.exists(PIPER_MODEL_PATH):
        print(f"ERROR: Model file not found at {PIPER_MODEL_PATH}", file=sys.stderr)
        print(f"Model directory contents: {os.listdir(model_dir) if os.path.exists(model_dir) else 'N/A'}", file=sys.stderr)
        print(f"", file=sys.stderr)
        print(f"To fix this, download the model file:", file=sys.stderr)
        print(f"  docker exec -it tangerina-piper-tts bash -c 'cd /app/models && wget https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/pt/pt_BR/faber/medium/pt_BR-faber-medium.onnx'", file=sys.stderr)
        print(f"  docker exec -it tangerina-piper-tts bash -c 'cd /app/models && wget https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/pt/pt_BR/faber/medium/pt_BR-faber-medium.onnx.json'", file=sys.stderr)
        print(f"", file=sys.stderr)
        print(f"Or mount a volume with the model file already present.", file=sys.stderr)
        print(f"Server will start but TTS requests will fail until model is available.", file=sys.stderr)
    
    app.run(host="0.0.0.0", port=5001, debug=False)

