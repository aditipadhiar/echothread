# File-based voice pipeline

Phase 1.7 connects local PCM WAV input to a generated WAV reply. `VoicePipeline` takes the existing `SpeechRecognizer`, `LLMProvider`, and `SpeechSynthesizer` interfaces. The CLIs wire them to MLX Whisper, Ollama, and Kokoro ONNX. Each benchmark run reuses one instance of each provider. Model loading remains inside the providers and their runtimes, and importing the pipeline does not start or load a model.

The pipeline validates the input WAV, transcribes it, and checks for a nonblank transcript. It sends the transcript as the user message alongside a configurable system prompt. It waits for the entire reply, rejects incomplete, token-limit, or blank responses, and passes the original reply text to TTS. It writes the PCM WAV with the existing synthesis result writer, validates the staged WAV using the existing audio validator, verifies its metadata against the synthesis result, and publishes it under a new filename.

The output directory must exist and support hard links, as APFS does. The temporary WAV is written beside the target and linked into place after validation. This protects existing destinations and source files from replacement. The single-run CLI requires the caller to create the parent directory. The benchmark creates a fresh run subdirectory.

## Setup and configuration

Use the existing Python 3.12 environment, installed STT and TTS extras, local model files, and local Ollama server. Phase 1.7 adds no dependencies. See the [STT guide](stt.md), [TTS guide](tts.md), and [Ollama setup](llm.md).

The default LLM is `llama3.2:latest`. Select `qwen2.5:7b` explicitly with `--llm-model`. There is no automatic routing. Both commands verify that the chosen LLM is installed locally and that the STT model path is a downloaded directory. They use the existing Ollama endpoint configuration and never start the daemon.

The default system prompt asks for concise, natural spoken support, short sentences, and acknowledgment of missing information. It bars invented customer and order details and claims of completed refunds, lookups, or order changes. Change it with `--system-prompt`. This prompt guides model behavior. Review the raw reply for unsupported claims and suitability for speech.

Use `--stt-model` and `--stt-language` to select the Whisper snapshot and language. Use `--tts-model`, `--tts-voices`, `--tts-voice`, `--tts-language`, and `--tts-speed` for Kokoro. The default voice is `af_heart`, US English, at speed 1.0. Generation defaults are temperature 0, context length 4096, maximum output 128 tokens, five-minute keep-alive, and a 120-second socket inactivity timeout. Override them with `--temperature`, `--context-length`, `--max-output-tokens`, `--keep-alive`, and `--timeout`. The default Ollama connection is loopback HTTP. `--no-llm-stream` requests a non-streaming LLM response and leaves TTFT unavailable.

## Timing and failures

All wall-clock stages use the same monotonic clock. The total starts just before input validation and ends after publication and staging cleanup, or after error handling on failure. CLI setup, model inventory checks, report writing, and benchmark scoring are outside the total. Monotonic timestamps have a process-local origin.

| Stage | Measured work |
| --- | --- |
| Input validation | Full PCM WAV validation and input metadata extraction |
| STT | Entire provider call, including the provider’s own input validation, lazy load if needed, decoding, and transcription |
| Transcript validation | Constructing the user message and rejecting empty text |
| LLM | Constructing the chat request through completion of the provider call |
| Response validation | Checking completion, token-limit status, and visible reply text |
| TTS | Constructing the TTS request, provider initialization if needed, phonemization, inference, PCM conversion, and extraction of synthesis metadata |
| WAV write | Creating staging space and opening, writing, and closing the staged WAV |
| Output validation | Reading back the WAV and comparing its metadata to the synthesis result |
| Output publish | Linking the validated WAV to the final path without replacing an existing file |

Unattributed overhead is total wall time minus the sum of these nonoverlapping stage intervals. Provider-reported STT processing time, LLM first-text and complete-response timing, Ollama server metrics (including model load time when reported), and TTS synthesis time are nested measurements. They are recorded separately and are never added to the pipeline stage durations. STT and TTS provider timings may include initialization. They do not isolate initialization cost. Input duration comes from the validated source WAV. Output duration comes from the validated generated WAV.

LLM TTFT is time to the first visible, non-whitespace text chunk, as observed by the LLM provider. Text chunks are used only for timing here. TTS begins after the entire reply is available. The pipeline produces a completed WAV and has no time-to-first-audio measurement.

A failed stage stops execution immediately. `VoicePipelineError` carries the stage, reason, elapsed stage timings, and intermediate results available at that point. An interrupted LLM call preserves partial text when the provider reports it. The CLIs exit 1 when an attempted pipeline run fails and 2 for setup or report-writing errors. The single CLI prints the transcript, generated response, stage timings, total duration, and output location when available. It does not play audio.

## First live run and benchmark

Run these commands from the EchoThread root in a regular Mac terminal. Use the existing local recordings or substitute your own PCM WAVs. Use a fresh filename for each single-run output and report.

```sh
curl --noproxy '*' -fsS http://127.0.0.1:11434/api/version
OLLAMA_HOST=127.0.0.1:11434 ollama list
mkdir -p artifacts/voice-pipeline

.venv/bin/python scripts/run_voice_pipeline.py \
  recordings/support.wav artifacts/voice-pipeline/support-reply.wav \
  --llm-model llama3.2:latest \
  --report benchmark-results/voice-first-run.json

.venv/bin/python scripts/benchmark_voice_pipeline.py \
  recordings/support.wav recordings/billing.wav \
  --manifest recordings/references.json --repeat 5 \
  --llm-model llama3.2:latest \
  --output benchmark-results/voice-llama.json
```

Pass one model per run. Model residency is uncontrolled. The first attempt is first-observed, and later attempts are subsequent. Provider reuse does not establish that a model remained resident. A failed first attempt leaves the successful first-observed summary empty. The subsequent summary uses successful totals and stage durations with mean, median, and nearest-rank p95.

An optional UTF-8 JSON manifest maps WAV paths relative to its directory, or absolute paths, to reference strings. The CLI uses the existing STT WER and CER normalization for samples with references and an available transcript. It reports input and output duration, WAV validation, generated text, and failure stage per attempt. Response quality is flagged for manual review. Unique inputs are counted by resolved path. More repeats of the same clips add timing observations with the same speech content. Small samples yield unstable percentiles.

Generated WAVs, transcripts, and raw reports can contain private information. Keep them under the existing ignored `artifacts/`, `recordings/`, and `benchmark-results/` directories.

## Resource observations on macOS

Collect a baseline before starting, then repeat the following commands in a second terminal during a dedicated resource-observation run. Record the timestamp and which stage or attempt was active when known.

```sh
date -u
ps -axo pid,rss,comm | awk '/[Pp]ython|[Oo]llama/'
OLLAMA_HOST=127.0.0.1:11434 ollama ps
curl --noproxy '*' -fsS http://127.0.0.1:11434/api/ps
/usr/bin/memory_pressure
/usr/bin/vm_stat
/usr/sbin/sysctl vm.swapusage
```

`ps` RSS is per-process resident memory in KiB on macOS. Identify the benchmark Python PID and Ollama server or runner PIDs separately. RSS cannot measure total unified-memory consumption or reliably attribute shared and accelerator allocations. `ollama ps` and `/api/ps` are server residency snapshots. They can miss transitions and do not account for Whisper or Kokoro. System memory pressure, VM counters, and swap usage are machine-wide observations. Activity Monitor’s Memory tab can show changes over the run. Compare against baseline and note other active workloads. This procedure does not determine peak unified memory, and no resource measurements were collected during implementation. [Ollama running models](https://docs.ollama.com/api/ps) · [Apple Activity Monitor memory guide](https://support.apple.com/en-euro/guide/activity-monitor/-actmntr1004/mac)

## Validation and limitations

```sh
.venv/bin/python -m pytest --ignore=tests/integration
ECHOTHREAD_TEST_VOICE_WAV=recordings/support.wav \
  .venv/bin/python -m pytest tests/integration/test_real_voice_pipeline.py
```

Tests use injected providers and synthetic WAVs. The optional integration test requires existing models and a running local Ollama instance. The retained live benchmark completed all ten attempts on the M1. See the [live results and listening observations](voice-pipeline-benchmark.md). The pipeline handles one recorded turn at a time. Capture, interruption handling, audio streaming, playback, and business actions remain outside this milestone.
