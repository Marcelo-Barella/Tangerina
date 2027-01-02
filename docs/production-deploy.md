# Production deployment

`docker-compose.prod.yaml` at the repository root runs the production stack as one Compose project named `tangerina`. It reuses the service definitions in `deploy/docker-compose.yaml` and `deploy/whisper/docker-compose.yml` through `extends`.

## Services

| Service | Host port | Starts |
|---|---|---|
| `tangerina-bot` | 5000 | Always |
| `piper-tts` | 5001 | Always |
| `whisper-asr` | 5002 | Always |
| `omnivoice-tts` | 5003 | `--profile omnivoice` |
| `chromadb-viz` | 8501 | `--profile chromadb-viz` |

The Whisper and Piper sidecars stay up when xAI is selected, so the bot can fall back to them at startup and when an xAI call fails.

## Requirements

- Docker Engine with Docker Compose v2.24 or later.
- `.env` at the repository root. See `.env.example`.
- `tangerina_persona.txt` at the repository root.

## Commands

Run these from the repository root.

```bash
docker compose -f docker-compose.prod.yaml config --quiet
docker compose -f docker-compose.prod.yaml up -d --build --wait
docker compose -f docker-compose.prod.yaml ps
docker compose -f docker-compose.prod.yaml logs -f tangerina-bot piper-tts whisper-asr
docker compose -f docker-compose.prod.yaml down
```

To rebuild one service, append its name: `up -d --build tangerina-bot`.

To drop the `-f` flag, add `COMPOSE_FILE=docker-compose.prod.yaml` to `.env`.

`config --quiet` validates without printing. Plain `config` prints the secrets from `.env`.

## Configuration

Put every setting in the root `.env`. The compose file sits next to it, so Compose also uses those values for `${VAR}` substitution. A variable exported in the shell takes precedence.

| Variable | Default | Effect |
|---|---|---|
| `WHISPER_PROVIDER` | `sidecar` | Bot STT provider. Set `xai` to use xAI |
| `WHISPER_SIDECAR_PROVIDER` | `local` | Sidecar backend: `local` or `openai-api` |
| `WHISPER_API_URL` | `http://whisper-asr:5002` | Whisper sidecar used by the bot |
| `PIPER_API_URL` | `http://piper-tts:5001` | Piper sidecar used by the bot |
| `WHISPER_MODEL` | `base` | Local Whisper model |
| `WHISPER_CPU_LIMIT` | `3` | CPU cores available to the Whisper sidecar |
| `WHISPER_MEM_LIMIT` | `3g` | Memory limit for the Whisper sidecar |
| `WHISPER_MEM_RESERVATION` | `2g` | Memory reservation for the Whisper sidecar |
| `INSTALL_LOCAL_EMBEDDINGS` | `false` | Build arg. `true` includes `sentence-transformers` and CPU-only PyTorch in the bot image |
| `TANGERINA_BIND_ADDRESS` | `127.0.0.1` | Host address for published ports |

`OPENAI_API_KEY` can stay in `.env` for embeddings or chat. It does not affect STT selection in this stack.

Docker refuses to start the sidecar when `WHISPER_CPU_LIMIT` exceeds the host's core count. Lower it on hosts with fewer than 3 cores. The sidecar sizes its PyTorch thread pool to the whole number of cores in that limit, with a minimum of one.

Leave `WHISPER_API_URL` and `PIPER_API_URL` unset to use the bundled sidecars. A `localhost` value points at the bot container itself and breaks voice. `OMNIVOICE_API_URL` is fixed to `http://omnivoice-tts:5003`.

Set `INSTALL_LOCAL_EMBEDDINGS=true` when `MEMORY_ENABLED=true` and `EMBEDDING_PROVIDER` is unset or `sentence_transformers`, then rebuild with `up -d --build tangerina-bot`. The bot image grows from about 1.5 GB to about 3 GB. Without it, local embeddings are unavailable and the bot starts with memory disabled. Leave it `false` with `EMBEDDING_PROVIDER=openai`. ChromaDB is always included.

All other settings in `.env` reach the bot unchanged, including `XAI_API_KEY`, `XAI_BASE_URL` and the chat fallback keys `ZHIPU_API_KEY`, `GEMINI_API_KEY` and `OPENAI_API_KEY`.

## Network exposure

Every compose file in the repository publishes ports on `127.0.0.1` by default. The APIs have no authentication, so keep that default on any internet-facing host and use an SSH tunnel for remote access:

```bash
ssh -L 5000:127.0.0.1:5000 user@host
```

The servers listen on `0.0.0.0` inside their containers so that Docker can forward traffic. The host binding is what limits access.

The files under `deploy/` read `TANGERINA_BIND_ADDRESS` from the shell, or from the root `.env` when run with `--env-file ../.env`.

## Data

- ChromaDB memory: volume `tangerina-chromadb-data`
- Piper models: volume `tangerina-piper-models`
- OmniVoice cache: volume `tangerina-omnivoice-cache`
- Whisper models: `deploy/whisper/cache`
- Bot logs: `logs/`

`down` keeps these. `down -v` deletes the volumes.

`./test.sh` and the `make` test targets run in a separate `tangerina-test` project defined in `deploy/docker-compose.test.yml`. That project declares no named volumes and shares no network or containers with this stack.

## Verification

```bash
docker compose -f docker-compose.prod.yaml ps
curl -fsS http://127.0.0.1:5000/health
curl -fsS http://127.0.0.1:5002/health
docker inspect -f '{{.HostConfig.NanoCpus}}' whisper-asr
scripts/smoke_voice_roundtrip.sh
```

`NanoCpus` is in billionths of a core, so `3000000000` means 3 cores.
