FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y \
    ffmpeg \
    curl \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONPATH=/app
ENV XDG_CACHE_HOME=/app/.cache
ENV WHISPER_MODEL=base
ENV WHISPER_LANGUAGE=pt

RUN pip install --no-cache-dir \
    flask \
    openai \
    openai-whisper

COPY features/ /app/features/
COPY deploy/whisper/server.py /app/server.py
COPY deploy/whisper/entrypoint.sh /app/entrypoint.sh
RUN chmod +x /app/server.py /app/entrypoint.sh
RUN python -c "import server"

EXPOSE 5002

HEALTHCHECK --interval=30s --timeout=10s --retries=3 --start-period=40s \
    CMD curl -f http://localhost:5002/health || exit 1

ENTRYPOINT ["/app/entrypoint.sh"]
CMD ["python", "/app/server.py"]
