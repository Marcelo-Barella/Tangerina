FROM python:3.11-slim AS builder

ENV PATH=/opt/venv/bin:$PATH \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

COPY deploy/install-cpu-torch.sh /usr/local/bin/install-cpu-torch

RUN python -m venv /opt/venv && \
    sh /usr/local/bin/install-cpu-torch whisper && \
    pip install flask openai

FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /opt/venv /opt/venv

ENV PATH=/opt/venv/bin:$PATH
ENV PYTHONPATH=/app
ENV XDG_CACHE_HOME=/app/.cache
ENV WHISPER_MODEL=base
ENV WHISPER_LANGUAGE=pt

<<<<<<< HEAD
COPY features/__init__.py /app/features/__init__.py
COPY features/voice_perf.py /app/features/voice_perf.py
COPY features/voice/__init__.py /app/features/voice/__init__.py
COPY features/voice/whisper_stt.py /app/features/voice/whisper_stt.py
COPY features/voice/openai_whisper_api.py /app/features/voice/openai_whisper_api.py
=======
RUN pip install --no-cache-dir \
    flask \
    openai \
    openai-whisper

COPY features/ /app/features/
>>>>>>> origin/main
COPY deploy/whisper/server.py /app/server.py
COPY deploy/whisper/entrypoint.sh /app/entrypoint.sh
RUN chmod +x /app/server.py /app/entrypoint.sh
RUN python -c "import server"

EXPOSE 5002

HEALTHCHECK --interval=30s --timeout=10s --retries=3 --start-period=40s \
    CMD curl -f http://localhost:5002/health || exit 1

ENTRYPOINT ["/app/entrypoint.sh"]
CMD ["python", "/app/server.py"]
