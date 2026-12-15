# EchoThread

**Connecting Conversations to Actions**

EchoThread is a local, turn-based voice and text assistant for a fictional e-commerce store. It turns a spoken request into a validated plan, runs read-only business tools, and speaks a concise reply from the returned records. The tool-enabled assistant was demonstrated on an Apple M1 MacBook Pro with 16 GB unified memory.

[Run the demo](#run-locally) · [Validation results](#validation) · [Architecture](#architecture) · [Repository structure](#repository-structure)

## What works

- **Voice turns** with microphone capture, speech endpoint detection, local transcription, synthesis, and speaker playback.
- **Grounded support answers** using six versioned synthetic orders and a registry limited to three distinct, read-only calls per turn.
- **Session context** for follow-up questions, with clarification on malformed or unknown identifiers and support for explicit corrections.
- **Text diagnostics** using the same agent, plus an existing no-tools voice mode and separate component benchmarks.

## Architecture

```mermaid
flowchart LR
    Mic[Microphone] --> VAD[Silero VAD and endpoint detection]
    VAD --> STT[MLX Whisper]
    STT --> A[Agent and session history]
    Text[Text CLI] --> A
    A --> LLM[Ollama JSON plan]
    LLM --> Gate[Validate tool calls and order ID]
    Gate --> Tools[Read-only tools and synthetic records]
    Tools --> Reply[Render reply from tool results]
    Reply --> Terminal[Terminal]
    Reply --> TTS[Kokoro TTS]
    TTS --> Speaker[Speaker]
```

The voice path is half-duplex. Capture closes before inference and reopens after playback. Ollama selects tools through structured JSON. EchoThread validates the plan and renders the final answer from tool results.

| Layer | Technology |
| --- | --- |
| Runtime and audio | Python 3.12, sounddevice, PortAudio/Core Audio |
| Voice detection | Silero VAD v6.2, ONNX Runtime CPU |
| Transcription | Whisper Base via MLX, FFmpeg for WAV input |
| Tool planning | Local Ollama with Llama 3.2 by default, Qwen 2.5 available explicitly |
| Synthesis | Kokoro-82M via ONNX Runtime, `af_heart` |

### Business tools

| Tool | Reads |
| --- | --- |
| `get_order_status(order_id)` | Delivery or cancellation status |
| `check_refund_eligibility(order_id)` | Eligibility and reason under fixed synthetic rules |
| `get_billing_details(order_id)` | Settled charges in integer cents and currency |

A refund check performs no transaction. See the [synthetic orders](src/echothread/business_tools/orders_v1.json) and [tool contract fixtures](benchmarks/business_tool_selection_v1.json).

### Example from live validation

> **User:** Can you check the status of order ET-1042?
>
> **Outcome:** ET-1042 was delayed.
>
> **User:** What charges are on that order and is it eligible for a refund?
>
> **Outcome:** It had two settled charges of $24.99 each and was eligible for a refund.

Outcomes are summarized from the user-reported session. The assistant reused the verified order ID and also repeated the status lookup on turn two.

## Validation

| Check | Result |
| --- | --- |
| Deterministic tests | 206 passed |
| Live tool-enabled voice session | 2 completed turns, with an order-ID follow-up |
| Live tool-enabled processing | 9.946 s and 14.491 s, excluding playback |
| Earlier WAV-to-WAV baseline | 10/10 successful, 7.623 s subsequent mean |
| Silero file benchmark | 6/6 successful, 0.171 ms subsequent mean ONNX call |

The live metrics are user-reported observations. Component and file-based timings have different boundaries. The results do not establish general tool-selection accuracy or low-latency conversation. [MVP validation](docs/mvp-validation.md) · [WAV pipeline benchmark](docs/voice-pipeline-benchmark.md) · [VAD benchmark](docs/vad-benchmark.md) · [Phase 1 benchmarks](docs/phase-1-feasibility.md)

## Run locally

Use native Python 3.12 on Apple Silicon macOS for the validated voice setup. Install [Ollama](https://ollama.com/download) and FFmpeg, then run from the repository root:

```sh
brew install ffmpeg
python3.12 -m venv .venv
.venv/bin/python -m pip install -e '.[dev,stt,tts,audio,vad]'
```

With the Ollama app or local server running, pull Llama. Qwen is optional.

```sh
ollama pull llama3.2:latest
# Optional alternate planner
ollama pull qwen2.5:7b
ollama list
```

For voice, download the local artifacts once. The file names below match the CLI defaults.

```sh
mkdir -p models/kokoro-82m models/silero-vad-v6.2
.venv/bin/python -c 'from huggingface_hub import snapshot_download; snapshot_download("mlx-community/whisper-base-mlx", local_dir="models/whisper-base-mlx")'
curl -fL --retry 2 -o models/kokoro-82m/kokoro-v1.0.onnx \
  https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/kokoro-v1.0.onnx
curl -fL --retry 2 -o models/kokoro-82m/voices-v1.0.bin \
  https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/voices-v1.0.bin
curl -fL --retry 2 -o models/silero-vad-v6.2/silero_vad.onnx \
  https://raw.githubusercontent.com/snakers4/silero-vad/v6.2/src/silero_vad/data/silero_vad.onnx
```

### Text and voice demos

```sh
.venv/bin/python scripts/run_business_agent.py --llm-model llama3.2:latest --history-turns 6
.venv/bin/python scripts/run_voice_assistant.py --business-tools --llm-model llama3.2:latest --max-turns 2
```

Grant microphone permission if prompted. Wait for **Listening** before speaking and **Listening again** before the follow-up. Use Ctrl+C to exit voice mode or `/exit` in text mode. [Audio setup and device selection](docs/audio-engine.md) · [Agent demo and configuration](docs/agentic-mvp.md)

### Tests

```sh
.venv/bin/python -m pytest --ignore=tests/integration
.venv/bin/python -m pip check
```

The deterministic suite uses synthetic inputs and mocked hardware and model providers. The integration tests are opt-in.

## Repository structure

| Path | Contents |
| --- | --- |
| [`src/echothread/`](src/echothread/) | Audio I/O, VAD, STT, LLM, TTS, conversation history, and orchestration |
| [`scripts/`](scripts/) | Demo CLIs, audio diagnostics, and benchmarks |
| [`benchmarks/`](benchmarks/) | Versioned synthetic evaluation datasets |
| [`tests/`](tests/) | Deterministic suite and opt-in integration tests |
| [`docs/`](docs/) | Architecture, setup, and validation reports |

## Limitations and roadmap

The MVP handles one synthetic order per turn. Spoken IDs can be mistranscribed, and the planner can select unnecessary lookups. Full-duplex conversation, barge-in, streaming TTS, autonomous workflows, and persistent customer data are outside this release.

Future work includes broader tool-selection evaluation, reducing excess calls and response time, measuring time to first audible output, and evaluating incremental audio processing and interruption handling.

## License

Original EchoThread code is available under the [MIT License](LICENSE).
Third-party models and dependencies retain their own licenses. This repository
does not distribute third-party model weights or binaries.
