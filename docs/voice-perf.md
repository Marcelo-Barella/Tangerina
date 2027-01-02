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
