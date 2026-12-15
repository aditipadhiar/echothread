# Local conversational voice MVP

The assistant listens for one utterance, closes the microphone, transcribes the utterance with Whisper, asks local Ollama for a reply, synthesizes it with Kokoro, and plays it through the selected speaker. It reopens the microphone after playback closes. This is a half-duplex loop. The existing file-based pipeline and benchmark commands remain available.

## Run on the Mac

From the repository root, use the Phase 1 and Phase 2 model assets and install the existing extras if needed:

```sh
.venv/bin/python -m pip install -e '.[dev,stt,tts,audio,vad]'
.venv/bin/python -m pip check
.venv/bin/python scripts/audio_devices.py
OLLAMA_HOST=127.0.0.1:11434 ollama list
```

If Ollama is stopped, start it in a separate terminal:

```sh
OLLAMA_HOST=127.0.0.1:11434 OLLAMA_NO_CLOUD=1 ollama serve
```

Run the assistant, wait for **Listening**, and ask about an order. Pause briefly mid-sentence to check that the turn stays open. After **Listening again**, ask a follow-up that refers to a detail you gave in the first turn. Use Ctrl+C to exit early. A session limited to two completed replies exits after the second playback.

```sh
.venv/bin/python scripts/run_voice_assistant.py \
  --llm-model llama3.2:latest --stt-model models/whisper-base-mlx \
  --vad-model models/silero-vad-v6.2/silero_vad.onnx \
  --tts-model models/kokoro-82m/kokoro-v1.0.onnx --tts-voice af_heart \
  --vad-threshold 0.5 --endpoint-silence-ms 800 --history-turns 6 --max-turns 2
```

By default the assistant uses the system input and output devices. Add `--input-device INDEX` and `--output-device INDEX` using indices from `audio_devices.py`. Capture requires 16 kHz mono PCM16. The output uses Kokoro's 24 kHz rate when the device accepts it and otherwise uses the existing resampler at the validated device default rate. Use `--llm-model qwen2.5:7b` to select the already-installed Qwen model. [Audio setup and microphone permissions](audio-engine.md) · [Silero model setup](vad.md) · [Whisper setup](stt.md) · [Kokoro setup](tts.md) · [Ollama setup](llm.md)

## Endpoint settings

Silero classifies 32 ms windows assembled from 20 ms capture frames. Durations round up to whole windows except the utterance cap, which rounds down. The threshold applies to each VAD window.

| Setting | CLI option | Requested default | Effective default |
| --- | --- | ---: | ---: |
| Speech probability | `--vad-threshold` | 0.5 | 0.5 |
| Consecutive speech for onset | `--speech-onset-ms` | 96 ms | 96 ms |
| Pre-roll before onset | `--pre-roll-ms` | 300 ms | up to 320 ms |
| Total speech required | `--min-speech-ms` | 250 ms | 256 ms |
| Consecutive silence to end | `--endpoint-silence-ms` | 800 ms | 800 ms |
| Maximum utterance including pre-roll | `--max-utterance-ms` | 30 s | 29.984 s |
| Initial speech wait | `--initial-timeout-ms` | 15 s | 15.008 s of audio |

A pause shorter than the silence threshold stays in the utterance, and resumed speech clears its silence counter. Very short candidates are rejected unless enough speech accumulates. Pre-roll, speech, and trailing silence are assembled in sample order and included once. A turn cutoff leaves pending samples outside the boundary unclassified. Any discontinuity or reported overflow aborts the listening interval. A stalled microphone read also ends the session. An initial speech timeout ends the session gracefully.

Each turn resets the accumulator, endpoint detector, and VAD stream state. Providers stay instantiated. Dialogue history consists of completed user and assistant pairs, bounded by `--history-turns`. Use `--history-turns 0` to disable it. A new CLI invocation starts a fresh history, and reusable sessions can call `ConversationHistory.reset()`. Whisper receives a temporary validated WAV that is removed after transcription, including on failure. The diagnostic does not retain microphone recordings.

The assistant uses the existing concise spoken-support prompt, which instructs it to acknowledge missing information and avoid invented details or unsupported actions. Blank transcriptions retry listening without adding history. Provider, playback, and capture errors stop the session with a stage label. The capture and playback handles are closed on Ctrl+C.

## Timing and validation

The terminal reports utterance duration including pre-roll and trailing silence, and the interval from the last speech-classified window to a silence endpoint. This latter value is based on audio indices and is unavailable for a maximum-duration cutoff. STT, LLM first visible text, full LLM response, and TTS times come from their providers. Processing wall time spans temporary WAV preparation through audio readiness and excludes playback. Playback wall time spans stream start, drain, and close. These overlapping provider and processing metrics should not be added together. Playback onset and acoustic time to first audio are unmeasured.

```sh
.venv/bin/python -m pytest --ignore=tests/integration
```

The deterministic suite exercises synthetic microphone frames, endpoint decisions, multi-turn provider coordination, and error cleanup. The user completed live microphone-to-speaker runs, including two tool-enabled turns. [Live MVP validation](mvp-validation.md) The MVP has no incremental STT, streaming TTS, barge-in, full-duplex audio, persistent memory, or business tools.
