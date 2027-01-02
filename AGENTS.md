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
| `chatbot/provider_errors.py`, `chatbot/chat_fallback.py` | Provider error classes and chat handoff to a fallback provider |
| `chatbot/memory_manager.py`, `chatbot/embedding_service.py` | Optional ChromaDB long-term memory |
| `chatbot/web_search_service.py` | Optional Tavily web search |
| `chatbot/tool_access.py` | Caller voice channel lookup and `SEND_Mensagem` permission checks |
| `chatbot/tool_response.py`, `chatbot/voice_join.py` | Replies after tool calls, join-voice intent detection |
| `features/discord/chatbot_reply.py` | Decides which messages trigger the bot and posts replies |
| `features/music/` | Voice connections (`music_bot.py`), playback API (`music_service.py`), Spotify |
| `features/voice/voice_commands.py` | `VoiceCommandSink`: capture, STT dispatch, command routing, listening mode |
| `features/voice/utterance_capture.py`, `features/voice/clip_splitter.py` | Per-speaker utterance capture, splitting clips for provider limits |
| `features/voice/dave.py`, `features/voice/voice_recv_patches.py` | DAVE decryption and runtime patches for voice receive |
| `features/voice/wake_word.py` | Fuzzy "Tangerina" matching |
| `features/voice/chimes.py` | Listening-mode chimes and echo detection |
| `features/voice/whisper_stt.py` | Clip metrics, prompt selection, transcript filtering |
| `features/tts/` | TTS clients and playback over music (`tts_handler.py`) |
| `features/voice_perf.py` | `[voice-perf]` structured logging |
| `docker-compose.prod.yaml` | Production stack |
| `deploy/` | Dockerfiles, compose files and sidecar servers |

### Text flow

A message triggers the bot when it contains "tangerina", mentions the bot or its role, or is a DM. `@everyone` and `@here` do not count as mentions. `BaseChatbot.generate_response_with_tools` runs the tool loop against `MusicService` and TTS, and `post_chatbot_reply` posts the result.

### Voice flow

1. Frames are DAVE-decrypted and Opus-decoded. `VoiceCommandSink.write`, on the receive thread, feeds them to `UtteranceCapture`, which detects speech per speaker with an adaptive noise floor and keeps 300 ms of pre-roll.
2. An utterance ends after `VOICE_END_SILENCE_SEC` of silence. Unbroken audio rolls over at a quiet point near 60 s. `process_speech` runs on the bot loop, drops short, quiet or chime-echo clips and builds a 48 kHz mono WAV.
3. The selected STT provider transcribes it and `filter_transcript` rejects prompt-shaped output.
4. `_route_speech` sends direct music commands to `MusicService`. A bare wake word opens a 5-second listening mode, which requires music to be playing. The next utterance goes to the chatbot, and the timeout waits for an answer already in progress.
5. The reply is posted to a text channel and spoken through xAI or Piper TTS.

Each stage logs one `[voice-perf]` line. See [docs/voice-perf.md](docs/voice-perf.md).

### Invariants

- Keep blocking I/O and inference off the event loop. Use `asyncio.to_thread`.
- Stop audio with `stop_playback` from `features/music/music_bot.py`. `VoiceRecvClient.stop()` also stops voice receive.
- `discord.py`, `davey` and `discord-ext-voice-recv` are pinned because `dave.py` and `voice_recv_patches.py` patch their internals. Revalidate those patches before changing a pin.
- Keep `features/voice_perf.py`, `whisper_stt.py` and `openai_whisper_api.py` importable without bot dependencies or `chatbot/`. The Whisper image copies `features/` and imports its server at build time.
- `.dockerignore` is an allowlist. Add any new top-level path that a Dockerfile copies. `deploy/Dockerfile` copies only `app.py`, `flask_routes.py`, `chatbot/` and `features/` into the runtime image.
- Wrap new voice stages in `voice_stage` and forward `utterance_headers()` to sidecars. Sidecars return the model they ran in `X-Voice-Model`, and the bot records it with `record_sidecar_model`. Chat providers call `record_model(model, fallback)`. `[voice-perf]` lines must never contain secrets or message text.
- Raise `ProviderError` for provider failures and log handoffs with `record_provider_fallback`. Add a new lookup-only tool to `READ_ONLY_TOOLS` in `chatbot/chat_fallback.py`.
- Tool handlers take the guild, user and voice channel from the turn context in `BaseChatbot._call_tool`. Never accept `guild_id`, `user_id` or a voice `channel_id` from the model. Add a tool that needs the caller's voice channel to `VOICE_CHANNEL_TOOLS` in `chatbot/tool_access.py`.
- The REST API and sidecars have no authentication. Do not expose their ports publicly.
- Replies shown to Discord users are in Brazilian Portuguese.

### Adding a provider

- Chat: subclass `BaseChatbot`, name the class `<Provider>Chatbot` (logging derives the provider from it) and register it in `provider_map` in `app.py`. To serve as an xAI fallback, honor `limit_to_single_attempt` and add it to `_keyed_fallback_chatbots`.
- STT: add a handler to `provider_map` in `_transcribe_audio` and a model in `_stt_model`. Use `transcribe_in_parts` when the provider limits clip length.
- TTS: implement `generate_speech(text, output_path=None) -> str`, register the client in `tts_providers` in `app.py` and add an entry to `HTTP_TTS_PROVIDERS`.
- Document new variables in `.env.example`, `README.md` and this file.

## Providers and environment variables

Configuration comes from the root `.env`. See `.env.example`. Chat, STT and TTS are selected independently. `grok` is an alias for `xai` in all three selectors.

| Stage | Selector | Values | Default |
|---|---|---|---|
| Chat | `MODEL_PROVIDER` | `zhipu`, `openai`, `gemini`, `xai` | `zhipu` |
| STT | `WHISPER_PROVIDER` | `openai-api`, `openai`, `sidecar`, `zhipu`, `xai` | `sidecar` in production. Elsewhere `openai-api` if `OPENAI_API_KEY` is set, else `sidecar` |
| TTS | `TTS_PROVIDER` | `elevenlabs`, `piper`, `omnivoice`, `xai` | `elevenlabs` |
| Whisper sidecar | `WHISPER_SIDECAR_PROVIDER` | `local`, `openai-api` | `local` |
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

Fallback targets are the Whisper sidecar for STT, Piper for TTS, and keyed chat providers in the order zhipu, gemini, openai.

- **Missing or placeholder key at startup:** the bot switches to the fallback. With no keyed chat provider, `UnavailableChatbot` returns a fixed reply.
- **Failed call at runtime:** that request goes once to the fallback, and chat tries each keyed provider in turn. xAI is not retried and the next request uses xAI again. A chat fallback continues the same turn without rerunning completed actions. `fallback_reason` holds the error class ([docs/voice-perf.md](docs/voice-perf.md)).

### OpenAI, Zhipu and Gemini

| Variable | Default | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | unset | Chat, `openai-api` STT in the bot or sidecar, OpenAI embeddings |
| `OPENAI_MODEL` | `gpt-4o-mini` | Chat model |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model |
| `ZHIPU_API_KEY` | unset | Chat (`glm-4-plus` with model fallbacks) and `glm-asr-2512` STT |
| `GEMINI_API_KEY` | unset | Chat (`gemini-2.5-flash-lite`, fallback `gemini-2.0-flash-exp`) |

Outside the xAI fallback, placeholder values copied from `.env.example` count as real keys.

### Whisper

| Variable | Default | Purpose |
|---|---|---|
| `WHISPER_SIDECAR_PROVIDER` | `local` | Sidecar backend. `openai-api` requires `OPENAI_API_KEY`. An invalid value stops the sidecar |
| `WHISPER_API_URL` | `http://whisper-asr:5002` | Sidecar URL |
| `WHISPER_LANGUAGE` | `pt` | Language for Whisper and xAI STT |
| `WHISPER_TRANSCRIPTION_TIMEOUT` | `30` | Seconds, for all remote STT providers |
| `WHISPER_MODEL` | `base` | Local model in the sidecar |
| `WHISPER_INITIAL_PROMPT` | built-in prompt | Prompt for clips of 4 s or more |
| `WHISPER_SHORT_INITIAL_PROMPT` | `Transcreva em português brasileiro.` | Prompt for clips under 2.5 s |
| `WHISPER_SHORT_CLIP_MAX_SEC`, `WHISPER_LONG_CLIP_MIN_SEC` | `2.5`, `4.0` | Prompt selection thresholds |
| `WHISPER_PROMPT_OVERLAP_REJECT` | `0.55` | Hallucination filter threshold |
| `WHISPER_CPU_LIMIT` | `3` | Sidecar CPU cap in production. Must not exceed the host's cores |
| `WHISPER_MEM_LIMIT`, `WHISPER_MEM_RESERVATION` | `3g`, `2g` | Sidecar container memory |

`OPENAI_API_KEY` alone does not change the sidecar backend.

### Piper and other TTS

| Variable | Default | Purpose |
|---|---|---|
| `PIPER_API_URL` | unset | Sidecar URL. Production defaults to `http://piper-tts:5001`. Elsewhere unset means a local subprocess, which the bot image lacks |
| `PIPER_MODEL_PATH` | `pt_BR-faber-medium.onnx` | Voice model path |
| `PIPER_BIN` | auto-detected | Piper executable |
| `ELEVEN_API_KEY` | unset | ElevenLabs key |
| `OMNIVOICE_API_URL`, `OMNIVOICE_TIMEOUT` | unset, `90` | OmniVoice sidecar client |

### Other

- `DISCORD_BOT_TOKEN` (required), `LOG_LEVEL` (`INFO`).
- `SPOTIFY_CLIENT_ID`, `SPOTIFY_CLIENT_SECRET`, `TAVILY_API_KEY`, `WEB_SEARCH_ENABLED` (`true`).
- Voice: `VOICE_END_SILENCE_SEC` (`0.7`), `VOICE_STT_WARMUP_SEC` (`1.5`), `VOICE_JOIN_READY_PHRASE` (`Tangerina pronta.`), `VOICE_RECONNECT_DEBOUNCE_SEC` (`10`), `VOICE_CRYPTO_RECONNECT_DEBOUNCE_SEC` (`15`), `VOICE_CRYPTO_ERROR_BURST` (`8`).
- Memory: `MEMORY_ENABLED` (`false`), `CHROMADB_PATH`, `CHROMADB_COLLECTION_NAME`, `SENTENCE_TRANSFORMER_MODEL`, `MAX_RETRIEVAL_RESULTS` (`10`), `MEMORY_SIMILARITY_THRESHOLD` (`0.3`, capped at `0.4`), `MEMORY_RETENTION_DAYS` (`30`), `RECENT_MEMORY_BUFFER_SIZE` (`3`).
- Deploy: `TANGERINA_BIND_ADDRESS` (`127.0.0.1`), `INSTALL_LOCAL_EMBEDDINGS` (`false`).

Local embeddings (`sentence_transformers`) are optional. Build with `INSTALL_LOCAL_EMBEDDINGS=true` or run `pip install -r requirements-local-embeddings.txt`. Without them memory is disabled at startup. ChromaDB is always installed.

## Deploy

| Compose file | Services |
|---|---|
| `docker-compose.prod.yaml` | Production project `tangerina`: `tangerina-bot` (5000), `piper-tts` (5001), `whisper-asr` (5002). `omnivoice-tts` (5003) and `chromadb-viz` (8501) behind the `omnivoice` and `chromadb-viz` profiles |
| `deploy/docker-compose.yaml` | Base definitions for the bot, Piper, OmniVoice and chromadb-viz. Starts all four when run directly |
| `deploy/whisper/docker-compose.yml` | Base definition for `whisper-asr`. Needs the external `tangerina-network` when run directly |
| `deploy/docker-compose.test.yml` | Isolated `tangerina-test` project used by `test.sh` |
| `deploy/piper/docker-compose.yml`, `deploy/omnivoice/docker-compose.yml` | Standalone variants. Their build context does not match the Dockerfile `COPY` paths, so use the files above |

Run from the repository root. See [docs/production-deploy.md](docs/production-deploy.md).

```bash
docker compose -f docker-compose.prod.yaml config --quiet
docker compose -f docker-compose.prod.yaml up -d --build --wait
docker compose -f docker-compose.prod.yaml logs -f tangerina-bot
```

- The production file extends the base definitions, so change shared service settings in the base files.
- Ports bind to `127.0.0.1` in every compose file.
- The production file reads all settings, including `${VAR}` substitutions, from the root `.env`. The files under `deploy/` substitute only from the shell unless run with `--env-file ../.env`.
- `tangerina-bot` and `whisper-asr` load `.env` through `env_file`, so a new bot setting needs no compose entry. Plain `docker compose config` prints secrets.
- Images use CPU-only torch through `deploy/install-cpu-torch.sh`. Do not add dependencies that pull CUDA builds.

### What to rebuild

| Changed files | Rebuild |
|---|---|
| `app.py`, `flask_routes.py`, `chatbot/`, `requirements.txt`, `requirements-local-embeddings.txt`, `deploy/Dockerfile`, `INSTALL_LOCAL_EMBEDDINGS` | `tangerina-bot` |
| `features/`, `deploy/install-cpu-torch.sh` | `tangerina-bot` and `whisper-asr` |
| `deploy/whisper/` | `whisper-asr` |
| `deploy/piper/` | `piper-tts` |
| `deploy/omnivoice/` | `omnivoice-tts` |
| `deploy/sanitize_text.py` | `piper-tts` and `omnivoice-tts` |
| `deploy/chromadb-viz/` | `chromadb-viz` |
| `.env`, compose settings, persona file | No rebuild. Recreate with `up -d` (`--force-recreate` for the persona file) |
| Docs, tests and `requirements-test.txt` | Nothing |

Rebuild with `docker compose -f docker-compose.prod.yaml up -d --build <service>`. Code is baked into the images, so `docker compose restart` picks up neither code nor `.env` changes.

## Tests

```bash
./test.sh unit          # unit tests in Docker, the expected pre-merge check
./test.sh integration
./test.sh all           # full suite with coverage
./test.sh build         # build the test image
```

`test.sh` and the `make` targets use `docker compose` with `deploy/docker-compose.test.yml` and the `test` stage of `deploy/Dockerfile`. Mount any new root file that tests read in that compose file.

Without Docker, matching CI:

```bash
pip install -r requirements.txt -r requirements-test.txt
pytest tests/ --cov=chatbot --cov=features --cov=flask_routes --cov-fail-under=70
```

- CI (`.github/workflows/test.yml`) runs the full suite on Python 3.10, 3.11 and 3.12 with a 70% coverage floor, and a `compose` job validates the production and test compose files. Keep code compatible with 3.10.
- The `Test Results` checks fail when tests fail. The `test (3.x)` jobs are still the gate, because a coverage failure appears only there.
- Before merging, resolve review findings or record why they will not be fixed.
- Mark unit tests with `pytestmark = pytest.mark.unit`. `./test.sh unit` deselects unmarked tests. Markers are strict (`pytest.ini`).
- `asyncio_mode = auto`, so async tests need no decorator.
- `app.py` initializes on import. Follow the import pattern in `tests/unit/test_app_startup.py`.
- Mock all provider HTTP and Discord in tests. Never start the bot with the production Discord token. Green tests do not prove live voice works, so state in the PR whether a voice change ran in a real call.
- For a Discord-free check of running sidecars, use `scripts/smoke_voice_roundtrip.sh` ([docs/voice-smoke.md](docs/voice-smoke.md)).
