# AGENTS.md

Guidance for coding agents working on Tangerina, a Brazilian Portuguese Discord bot for chat, music and voice. User-facing documentation lives in [README.md](README.md) and is written in Portuguese.

## Engineering rule

> Do the hard, right thing. Reject workarounds, embrace the pain, and fix root causes. Caching, timeouts, limits, caps are a crutch until the code is fast. Push to the limits of physics. On hot paths and scale, never accept the first working result. Compute hardware limits in bandwidth, cycles, cores, or frame time, iterate hard until near them, and keep only measured gains. Leave cold bugfixes simple.

- Ship production-grade changes only. No temporary solutions.
- Report before and after measurements for performance work.
- Do not add code comments or emojis, and do not mix unrelated cleanup into a change.

## Architecture

`app.py` is the single entry point. It reads configuration, builds the services, runs the Flask API in a daemon thread on port 5000 and the discord.py client on the main asyncio loop.

| Path | Responsibility |
|---|---|
| `app.py` | Startup, provider selection, Discord events, wiring |
| `flask_routes.py` | REST API. Calls into the bot loop with `run_coroutine_threadsafe` |
| `chatbot/model_helper.py` | `BaseChatbot`: system prompt, persona, tool schema, tool loop |
| `chatbot/*_integration.py` | One `BaseChatbot` subclass per chat provider |
| `chatbot/xai_config.py` | Shared xAI key, endpoint and HTTP helpers |
| `chatbot/memory_manager.py`, `chatbot/embedding_service.py` | Optional ChromaDB long-term memory |
| `chatbot/web_search_service.py` | Optional Tavily web search |
| `chatbot/tool_response.py`, `chatbot/voice_join.py` | Replies after tool calls, join-voice intent detection |
| `features/discord/chatbot_reply.py` | Decides which messages trigger the bot and posts replies |
| `features/music/` | Voice connections (`music_bot.py`), playback API (`music_service.py`), Spotify |
| `features/voice/voice_commands.py` | `VoiceCommandSink`: capture, STT dispatch, command routing, listening mode |
| `features/voice/dave.py`, `features/voice/voice_recv_patches.py` | DAVE decryption and runtime patches for voice receive |
| `features/voice/wake_word.py` | Fuzzy "Tangerina" matching |
| `features/voice/chimes.py` | Listening-mode chimes and echo detection |
| `features/voice/whisper_stt.py` | Clip metrics, prompt selection, transcript filtering |
| `features/tts/` | TTS clients and playback over music (`tts_handler.py`) |
| `features/voice_perf.py` | `[voice-perf]` structured logging |
| `deploy/` | Dockerfiles, compose files and sidecar servers |

### Text flow

A message triggers the bot when it contains "tangerina", mentions the bot or its role, or is a DM. `BaseChatbot.generate_response_with_tools` runs the tool loop against `MusicService` and TTS, and `post_chatbot_reply` posts the result.

### Voice flow

1. Frames are DAVE-decrypted, Opus-decoded and buffered per user in `VoiceCommandSink.write`, which runs on the receive thread.
2. When the user stops speaking, `process_speech` runs on the bot loop, drops short, quiet or chime-echo clips and builds a 48 kHz mono WAV.
3. The selected STT provider transcribes it and `filter_transcript` rejects prompt-shaped output.
4. `_route_speech` sends direct music commands to `MusicService`. A bare wake word opens a 5-second listening mode, which requires music to be playing. The next utterance goes to the chatbot.
5. The reply is posted to a text channel and spoken through xAI or Piper TTS.

Each stage logs one `[voice-perf]` line. See [docs/voice-perf.md](docs/voice-perf.md).

### Invariants

- Keep blocking I/O and inference off the event loop. Use `asyncio.to_thread`.
- `discord.py`, `davey` and `discord-ext-voice-recv` are pinned because `dave.py` and `voice_recv_patches.py` patch their internals. Revalidate those patches before changing a pin.
- Keep `features/voice_perf.py`, `whisper_stt.py` and `openai_whisper_api.py` importable without bot dependencies. The Whisper image copies them individually, so any new import there needs a matching `COPY` in `deploy/whisper/Dockerfile`.
- Wrap new voice stages in `voice_stage` and forward `utterance_headers()` to sidecars. `[voice-perf]` lines must never contain secrets or message text.
- The REST API and sidecars have no authentication. Do not expose their ports publicly.
- Replies shown to Discord users are in Brazilian Portuguese.

### Adding a provider

- Chat: subclass `BaseChatbot`, name the class `<Provider>Chatbot` (logging derives the provider from it) and register it in `provider_map` in `app.py`.
- STT: add a handler to `provider_map` in `_transcribe_audio` and a model in `_stt_model`.
- TTS: implement `generate_speech(text, output_path=None) -> str`, register the client in `tts_providers` in `app.py` and add an entry to `HTTP_TTS_PROVIDERS`.
- Document new variables in `.env.example`, `README.md` and this file.

## Providers and environment variables

Configuration comes from the root `.env`. See `.env.example`. Chat, STT and TTS are selected independently. `grok` is an alias for `xai` in all three selectors.

| Stage | Selector | Values | Default |
|---|---|---|---|
| Chat | `MODEL_PROVIDER` | `zhipu`, `openai`, `gemini`, `xai` | `zhipu` |
| STT | `WHISPER_PROVIDER` | `openai-api`, `openai`, `sidecar`, `zhipu`, `xai` | `openai-api` if `OPENAI_API_KEY` is set, else `sidecar` |
| TTS | `TTS_PROVIDER` | `elevenlabs`, `piper`, `omnivoice`, `xai` | `elevenlabs` |
| Embeddings | `EMBEDDING_PROVIDER` | `sentence_transformers`, `openai` | `sentence_transformers` |

`WHISPER_PROVIDER=openai` runs Whisper `medium` inside the bot process and needs the `openai-whisper` package. `openai-api` calls the hosted `whisper-1` API. An unknown STT value falls back to `zhipu`. Voice replies and the join cue speak only with `xai` or `piper`.

### xAI

| Variable | Default | Purpose |
|---|---|---|
| `XAI_API_KEY` | unset | Shared by chat, STT and TTS |
| `XAI_BASE_URL` | `https://api.x.ai/v1` | API base URL |
| `XAI_MODEL` | `grok-4.3` | Chat model (`/responses`) |
| `XAI_STT_MODEL` | `grok-voice-transcribe-2.0` | STT model (`/stt`) |
| `XAI_STT_EXTRA_KEYTERMS` | empty | Comma-separated extra keyterms, 100 total, 50 characters each |
| `XAI_TTS_VOICE` | `eve` | TTS voice (`/tts`, fixed `pt-BR` WAV) |

When xAI is selected and the key is missing or a placeholder, startup falls back to the Whisper sidecar for STT, Piper for TTS, and the first keyed provider among zhipu, gemini and openai for chat. With no keyed chat provider, `UnavailableChatbot` returns a fixed reply. Runtime API errors are not retried on another provider.

### OpenAI, Zhipu and Gemini

| Variable | Default | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | unset | Chat, `openai-api` STT, Whisper sidecar, OpenAI embeddings |
| `OPENAI_MODEL` | `gpt-4o-mini` | Chat model |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model |
| `ZHIPU_API_KEY` | unset | Chat (`glm-4-plus` with model fallbacks) and `glm-asr-2512` STT |
| `GEMINI_API_KEY` | unset | Chat (`gemini-2.5-flash-lite`, fallback `gemini-2.0-flash-exp`) |

Outside the xAI fallback, placeholder values copied from `.env.example` count as real keys.

### Whisper

| Variable | Default | Purpose |
|---|---|---|
| `WHISPER_API_URL` | `http://whisper-asr:5002` | Sidecar URL |
| `WHISPER_LANGUAGE` | `pt` | Language for Whisper and xAI STT |
| `WHISPER_TRANSCRIPTION_TIMEOUT` | `30` | Seconds, for all remote STT providers |
| `WHISPER_MODEL` | `base` | Local model in the sidecar |
| `WHISPER_INITIAL_PROMPT` | built-in prompt | Prompt for clips of 4 s or more |
| `WHISPER_SHORT_INITIAL_PROMPT` | `Transcreva em português brasileiro.` | Prompt for clips under 2.5 s |
| `WHISPER_SHORT_CLIP_MAX_SEC`, `WHISPER_LONG_CLIP_MIN_SEC` | `2.5`, `4.0` | Prompt selection thresholds |
| `WHISPER_PROMPT_OVERLAP_REJECT` | `0.55` | Hallucination filter threshold |
| `WHISPER_MEM_LIMIT`, `WHISPER_MEM_RESERVATION` | `3g`, `2g` | Sidecar container memory |

The sidecar uses the OpenAI API when `OPENAI_API_KEY` is set, unless `WHISPER_PROVIDER` is `xai` or `grok`. Otherwise it runs local Whisper.

### Piper and other TTS

| Variable | Default | Purpose |
|---|---|---|
| `PIPER_API_URL` | unset | Sidecar URL. Required in Docker: `http://piper-tts:5001`. Unset means a local subprocess |
| `PIPER_MODEL_PATH` | `pt_BR-faber-medium.onnx` | Voice model path |
| `PIPER_BIN` | auto-detected | Piper executable |
| `ELEVEN_API_KEY` | unset | ElevenLabs key |
| `OMNIVOICE_API_URL`, `OMNIVOICE_TIMEOUT` | unset, `90` | OmniVoice sidecar client |

### Other

- `DISCORD_BOT_TOKEN` (required), `LOG_LEVEL` (`INFO`).
- `SPOTIFY_CLIENT_ID`, `SPOTIFY_CLIENT_SECRET`, `TAVILY_API_KEY`, `WEB_SEARCH_ENABLED` (`true`).
- Voice: `VOICE_STT_WARMUP_SEC` (`1.5`), `VOICE_JOIN_READY_PHRASE` (`Tangerina pronta.`), `VOICE_RECONNECT_DEBOUNCE_SEC` (`10`), `VOICE_CRYPTO_RECONNECT_DEBOUNCE_SEC` (`15`), `VOICE_CRYPTO_ERROR_BURST` (`8`).
- Memory: `MEMORY_ENABLED` (`false`), `CHROMADB_PATH`, `CHROMADB_COLLECTION_NAME`, `SENTENCE_TRANSFORMER_MODEL`, `MAX_RETRIEVAL_RESULTS` (`10`), `MEMORY_SIMILARITY_THRESHOLD` (`0.3`, capped at `0.4`), `MEMORY_RETENTION_DAYS` (`30`), `RECENT_MEMORY_BUFFER_SIZE` (`3`).

## Deploy

| Compose file | Services |
|---|---|
| `deploy/docker-compose.yaml` | `tangerina-bot` (5000), `piper-tts` (5001), `omnivoice-tts` (5003), `chromadb-viz` (8501), plus test services behind profiles |
| `deploy/whisper/docker-compose.yml` | `whisper-asr` (5002). Needs the external `tangerina-network` |
| `deploy/piper/docker-compose.yml`, `deploy/omnivoice/docker-compose.yml` | Standalone variants. Their build context does not match the Dockerfile `COPY` paths, so use the main file |
| `deploy/docker-compose.test.yml` | Legacy standalone test stack. `test.sh` does not use it |

Run from `deploy/`:

```bash
docker compose up -d --build tangerina-bot piper-tts
docker compose -f whisper/docker-compose.yml up -d --build
docker compose logs -f tangerina-bot
```

A plain `docker compose up -d` also starts `omnivoice-tts` and `chromadb-viz`. Name the services you need.

On a host that already runs the stack, check `docker compose ls` first and reuse its project name and compose files. The commands above would otherwise target a different project.

`tangerina-bot` and `whisper-asr` load the root `.env` through `env_file`. Values written as `${VAR:-default}` under `environment` are interpolated from the shell or a `.env` next to the compose file, and they override the root `.env`. Add new bot settings to `.env` only, or pass `--env-file ../.env`.

### What to rebuild

| Changed files | Rebuild |
|---|---|
| `app.py`, `flask_routes.py`, `chatbot/`, `features/`, `requirements*.txt`, `deploy/Dockerfile` | `tangerina-bot` |
| `features/voice_perf.py`, `features/voice/whisper_stt.py`, `features/voice/openai_whisper_api.py`, `features/__init__.py`, `features/voice/__init__.py` | `tangerina-bot` and `whisper-asr` |
| `deploy/whisper/` | `whisper-asr` |
| `deploy/piper/` | `piper-tts` |
| `deploy/omnivoice/` | `omnivoice-tts` |
| `deploy/sanitize_text.py` | `piper-tts` and `omnivoice-tts` |
| `deploy/chromadb-viz/` | `chromadb-viz` |
| `.env`, compose settings, persona file | No rebuild. Recreate with `docker compose up -d` (`--force-recreate` for the persona file) |
| Docs and tests | Nothing |

Rebuild with `docker compose up -d --build <service>`. Code is baked into the images, so `docker compose restart` picks up neither code nor `.env` changes.

## Tests

```bash
./test.sh unit          # unit tests in Docker, the expected pre-merge check
./test.sh integration
./test.sh all           # full suite with coverage
```

`test.sh` calls `docker-compose`. If only the Compose plugin is installed, put a `docker-compose` shim on `PATH`. Compose also requires a root `.env` file to exist; an empty one is enough for tests.

Without Docker, matching CI:

```bash
pip install -r requirements.txt -r requirements-test.txt
pytest tests/ --cov=chatbot --cov=features --cov=flask_routes --cov-fail-under=70
```

- CI (`.github/workflows/test.yml`) runs the full suite on Python 3.10, 3.11 and 3.12 with a 70% coverage floor. Keep code compatible with 3.10.
- Before merging, confirm the pytest outcome in the log of each `test (3.x)` job. The `Test Results` checks can stay green when tests fail. Resolve review findings or record why they will not be fixed.
- Mark unit tests with `pytestmark = pytest.mark.unit`. `./test.sh unit` deselects unmarked tests. Markers are strict (`pytest.ini`).
- `asyncio_mode = auto`, so async tests need no decorator.
- `app.py` initializes on import. Follow the import pattern in `tests/unit/test_app_startup.py`.
- Only the `tangerina-test-unit` service mounts `deploy/` and `scripts/`.
- `test.sh` takes the whole `deploy` compose project down before each run, and `./test.sh clean` also deletes its volumes. Never run `test.sh` or `make clean` on a host running the bot.
- Mock all provider HTTP and Discord in tests. Never start the bot with the production Discord token. Green tests do not prove live voice works, so state in the PR whether a voice change ran in a real call.
- For a Discord-free check of running sidecars, use `scripts/smoke_voice_roundtrip.sh` ([docs/voice-smoke.md](docs/voice-smoke.md)).
