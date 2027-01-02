## Whisper ASR sidecar

HTTP transcription service used when `WHISPER_PROVIDER=sidecar` or when xAI STT falls back. It runs local `openai-whisper` by default. `OPENAI_API_KEY` and `WHISPER_PROVIDER` do not change its backend.

### Defaults

- **Provider**: `local` (`WHISPER_SIDECAR_PROVIDER`)
- **Language**: `pt`
- **Port**: `5002`
- **Local model cache**: `deploy/whisper/cache`

### Provider

Set `WHISPER_SIDECAR_PROVIDER` in the repo root `.env`:

| Value | Backend |
|---|---|
| `local` (default) | Local `openai-whisper` with `WHISPER_MODEL` |
| `openai-api` | OpenAI Whisper API (`whisper-1`), requires `OPENAI_API_KEY` |

The sidecar refuses to start when the value is unknown or when `openai-api` has no `OPENAI_API_KEY`.

### Prerequisite: docker network

For production, use `docker-compose.prod.yaml` at the repo root, which starts this sidecar with the bot. See [docs/production-deploy.md](../../docs/production-deploy.md). The steps below run it on its own.

This compose file attaches to the external network `tangerina-network` (same as `deploy/piper/docker-compose.yml`).

If you don't have it yet:

```bash
docker network create tangerina-network
```

### Run

From `deploy/whisper/`:

```bash
docker compose up --build -d
```

The port is published on `127.0.0.1` only. Variables from the repo root `.env` are loaded via `env_file`.

### Healthcheck

```bash
curl -sS http://localhost:5002/health
```

### Transcribe (multipart/form-data)

```bash
curl -sS \
  -F "file=@./your_audio.wav" \
  http://localhost:5002/transcribe
```

### Bot without sidecar

If `OPENAI_API_KEY` is set and `WHISPER_PROVIDER` is empty, the bot uses `openai-api` directly (no sidecar container required).

### Configuration

```bash
WHISPER_LANGUAGE=pt docker compose up --build -d
```

For the local provider:

```bash
WHISPER_MODEL=base WHISPER_LANGUAGE=pt docker compose up --build -d
```

### Adding imports

The image contains the whole `features/` package. The build imports `server.py` and fails on a missing module. If the sidecar starts importing another package, such as `chatbot/`, add a `COPY` for it in `deploy/whisper/Dockerfile`.
