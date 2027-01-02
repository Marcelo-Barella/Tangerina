# Voice performance logs

Each voice stage writes one `[voice-perf]` line in `key=value` form. Logging is always on and needs no new environment variables. Rebuild the `tangerina-bot`, `piper-tts` and `whisper-asr` images to enable it.

## Example

```text
[voice-perf] utterance_id=1e90840b7444 stage=stt provider=xai model=grok-voice-transcribe-2.0 audio_in_ms=820 latency_ms=412 text_len=9 fallback=false fallback_reason=none error=none ok=true
[voice-perf] utterance_id=1e90840b7444 stage=wake provider=keyword model=tangerina audio_in_ms=none latency_ms=0 text_len=9 fallback=false fallback_reason=none error=none ok=true
[voice-perf] utterance_id=1e90840b7444 stage=stt provider=xai model=grok-voice-transcribe-2.0 audio_in_ms=1900 latency_ms=538 text_len=24 fallback=false fallback_reason=none error=none ok=true
[voice-perf] utterance_id=1e90840b7444 stage=wake provider=keyword model=tangerina audio_in_ms=none latency_ms=0 text_len=24 fallback=false fallback_reason=none error=none ok=true
[voice-perf] utterance_id=1e90840b7444 stage=llm provider=xai model=grok-4.3 audio_in_ms=none latency_ms=1275 text_len=27 fallback=false fallback_reason=none error=none ok=true
[voice-perf] utterance_id=1e90840b7444 stage=tts provider=xai model=eve audio_in_ms=none audio_out_ms=2100 latency_ms=690 text_len=27 fallback=false fallback_reason=none error=none ok=true
[voice-perf] utterance_id=1e90840b7444 stage=playback provider=discord model=none audio_in_ms=2100 latency_ms=35 text_len=27 fallback=false fallback_reason=none error=none ok=true
```

Fallback and sidecar lines:

```text
[voice-perf] utterance_id=7c41d09e55a2 stage=stt component=whisper-sidecar provider=local model=base audio_in_ms=1900 latency_ms=2310 text_len=24 fallback=false fallback_reason=none error=none ok=true
[voice-perf] utterance_id=7c41d09e55a2 stage=stt provider=sidecar model=base audio_in_ms=1900 latency_ms=2342 text_len=24 fallback=true fallback_reason=missing_key error=none ok=true
[voice-perf] utterance_id=7c41d09e55a2 stage=tts component=piper-sidecar provider=piper model=pt_BR-faber-medium audio_in_ms=none audio_out_ms=2050 latency_ms=480 text_len=27 fallback=false fallback_reason=none error=none ok=true
[voice-perf] utterance_id=7c41d09e55a2 stage=tts provider=piper model=pt_BR-faber-medium audio_in_ms=none audio_out_ms=2050 latency_ms=497 text_len=27 fallback=true fallback_reason=missing_key error=none ok=true
```

## Reading the lines

- `utterance_id` is shared by every stage of one request. The question spoken after the wake word reuses the wake word's id. The bot sends the id to the sidecars in the `X-Utterance-Id` header.
- `wake` follows `stt` because the wake word is matched in the transcript.
- `latency_ms` is the time spent in the stage. For `llm` it includes memory lookups. For `playback` it ends when audio starts playing.
- `text_len` is the transcript length for `stt` and `wake`, and the reply length for the other stages.
- `audio_in_ms` is the duration of audio entering a stage. `audio_out_ms` appears only on `tts` and is the duration of the generated audio, estimated from the 128 kbps MP3 size for ElevenLabs.
- `model` is the voice id for xAI TTS, which has no model parameter. For `llm` it is the model that served the last successful call, and `fallback_reason=model_error` stays set when any call in the stage used a fallback model. The Whisper and Piper sidecars return the model they ran in the `X-Voice-Model` response header, and the bot reports that value. When no such header arrives, as with a timeout, an older sidecar image or OmniVoice, the bot reports the model from its own environment.
- `fallback_reason` values: `missing_key`, `unknown_provider`, `model_error`, `mixing_failed`. When xAI falls back to the Whisper sidecar, the bot line carries `missing_key`. The sidecar line never carries a fallback reason, because `WHISPER_SIDECAR_PROVIDER` selects its backend explicitly.
- `error` is a short code such as `http_429`, `timeout`, `connection_error`, `not_configured` or an exception class name. A reply dropped because the voice client disconnected writes a `playback` line with `error=voice_disconnected` and no `tts` line. Lines carry no keys, auth headers or message text.
- Fields that do not apply are `none`.

## Runtime fallback for xAI

When an xAI STT, TTS or chat call fails, the same request goes once to another provider. xAI is not retried and the next request tries xAI again.

- `stt` uses the local Whisper sidecar at `WHISPER_API_URL`. An empty transcript is a valid result.
- `tts` uses Piper. In Docker this needs `PIPER_API_URL=http://piper-tts:5001`. With Piper available, `/tts/speak` waits up to 60 s so that both attempts fit.
- `llm` tries each keyed provider once, in the order zhipu, gemini, openai. These clients run with SDK retries off and the same 60 s timeout as xAI.

The line shows the provider and model that served the request, `fallback=true`, and the class of the failure in `fallback_reason`. `latency_ms` includes the failed attempt. If the fallback also fails, `error` holds its error. Several failures in one chat turn are joined with commas.

| `fallback_reason` | Cause |
|---|---|
| `timeout` | Client timeout, HTTP 408 or 504 |
| `connection_error` | Connection refused, reset or cut off |
| `auth_error` | HTTP 401 or 403, or HTTP 400 for an incorrect key |
| `quota_exceeded` | HTTP 402, or exhausted credits and spending limits |
| `rate_limited` | HTTP 429 |
| `not_found` | HTTP 404, such as an unknown model or voice |
| `invalid_request` | Any other HTTP 4xx or an invalid URL |
| `server_error` | Any other HTTP 5xx or an error inside a 200 response |
| `invalid_response` | Malformed JSON, tool call or audio |
| `empty_response` | Chat reply with no text and no tool call |
| `missing_key` | `XAI_API_KEY` absent at call time |
| `provider_error` | Unclassified error from a fallback chat provider |

```text
[voice-perf] utterance_id=3b9e1f07a2c4 stage=stt provider=sidecar model=base audio_in_ms=1900 latency_ms=640 text_len=24 fallback=true fallback_reason=rate_limited error=none ok=true
```

A chat fallback continues the same turn. The next provider receives the results of the tools already executed, and actions that already took effect, such as `MusicPlay` or `SEND_Mensagem`, cannot run again in that turn. Lookups and actions that were rejected remain available. Text chat has no `[voice-perf]` line and logs the same reason in a warning.

## Greps

Run these from `deploy/`. `whisper-asr` lives in its own compose file.

```bash
docker compose logs -f tangerina-bot piper-tts | grep '\[voice-perf\]'
docker compose -f whisper/docker-compose.yml logs -f whisper-asr | grep '\[voice-perf\]'

{ docker compose logs --no-color tangerina-bot piper-tts; docker compose -f whisper/docker-compose.yml logs --no-color whisper-asr; } | grep 'utterance_id=1e90840b7444'

docker compose logs tangerina-bot | grep '\[voice-perf\]' | grep 'stage=tts'
docker compose logs tangerina-bot | grep '\[voice-perf\]' | grep 'fallback=true'
docker compose logs tangerina-bot | grep '\[voice-perf\]' | grep 'ok=false'
```
