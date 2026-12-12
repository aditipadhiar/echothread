# EchoThread

**Real-Time Agentic Voice AI & Autonomous Workflow Engine**

*Connecting Conversations to Actions.*

## Project statement

EchoThread is a local-first voice AI project for turning spoken conversations into business actions. Its first planned demonstration is customer support using simulated enterprise data and APIs.

## Problem statement

A customer may explain a problem, ask for an account lookup, and change their request while work is underway. A support agent needs to preserve context across those turns, adapt pending actions when interrupted, and explain what happened in a spoken response.

## Proposed capabilities

- Transcribe speech and produce natural spoken responses with local models.
- Track conversation context across turns and handle interruptions during playback or workflow execution.
- Plan and revise multi-step workflows against simulated business APIs.
- Evaluate response latency, interruption handling, and workflow correctness using repeatable scenarios.

## Proposed architecture

Audio would enter through LiveKit and WebRTC. Silero VAD would detect speech, MLX Whisper would transcribe it, and Kokoro would synthesize replies. An agent built with LangGraph and backed by Ollama would use conversation state to plan actions and call simulated business tools. FastAPI and a React/TypeScript client are candidates for the service and interface layers.

Each component is provisional. Feasibility testing on the target Apple Silicon machine will guide adoption and integration.

## Development roadmap

1. **Phase 1.3 · Repository foundation.** Establish the Python package, development environment, and import smoke test.
2. **Phase 1.4 · Local speech recognition.** Add file-based MLX Whisper transcription and reproducible benchmarking. Validate speech recognition on the target M1 and document the initial model choice.
3. **Phase 1.5 · Local speech synthesis.** Add Kokoro-82M WAV output and a reproducible synthesis benchmark.
4. **Phase 1.6 · Local language model.** Implement Ollama chat and benchmark latency and objective tasks across installed models.
5. **Phase 1.7 · File-based voice feasibility.** Connect STT, LLM, and TTS in a sequential voice-to-voice pipeline and measure it on the target Mac.
6. **Conversation loop.** Integrate audio input and playback, conversation state, and interruption handling.
7. **Workflow demonstration.** Add simulated enterprise tools, execution planning, and replanning.
8. **Interface and evaluation.** Validate transport and service choices, build the demo interface, and run repeatable end-to-end scenarios.

## Local-first design principles

- Keep inference and development data on the local machine.
- Use simulated enterprise data and APIs for the demonstration.
- Keep secrets in local configuration outside version control.
- Keep component boundaries explicit, type public interfaces, and test behavior incrementally.
- Adopt dependencies after feasibility testing. The project requires zero paid APIs or cloud services.

## Current implementation status

Phase 1.4 implements local PCM WAV transcription, audio validation, and a JSON benchmark CLI. Whisper Base with MLX is the provisional STT model for the initial voice pipeline. On the Apple M1, the corrected benchmark completed 10 of 10 attempts across two recordings, with 0.00% mean WER and CER, 208 ms warm mean latency, and 243 ms warm p95. These results are limited to the two benchmark recordings. Live audio and streaming remain planned.

[Benchmark results and methodology](docs/stt-benchmark.md) · [Local STT setup](docs/stt.md)

Phase 1.5 implements local 24 kHz mono WAV synthesis with Kokoro-82M via ONNX. The provisional US English `af_heart` configuration completed 10 of 10 attempts across two texts, with a 1.81 s first call, 596 ms warm mean, 690 ms warm p95, and 0.274× warm RTF. The independently measured STT and TTS warm means sum to 803 ms. Phase 1.7 measured sequential WAV-to-WAV latency. Real-time voice latency and time to first audio remain unmeasured. [TTS benchmark](docs/tts-benchmark.md) · [TTS setup](docs/tts.md)

Phase 1.6 implements local Ollama chat with text streaming, structured JSON, and a synthetic customer-support benchmark for Llama 3.2 and Qwen 2.5. The M1 comparison completed all 48 attempts. Llama averaged 203 ms to first visible text on subsequent calls with 50% objective accuracy. Qwen averaged 460 ms with 75% objective accuracy. Both reached 100% schema validity on structured attempts. Llama is provisional for latency-sensitive conversation, and Qwen remains a candidate for complex structured tasks. [LLM benchmark](docs/llm-benchmark.md) · [LLM setup](docs/llm.md)

Phase 1.7 implements a sequential local WAV-to-WAV pipeline using Whisper Base, Ollama, and Kokoro. It defaults to Llama 3.2 and reports stage timings, validated output WAV metadata, and failures. Phase 1 is complete. The live integrated run completed 10/10 attempts with validated WAVs and 0% WER and CER on two retained recordings. Subsequent mean latency was 7,622.54 ms and p95 was 7,889.44 ms, missing the targets below 2 and 3 seconds. Functional file-based feasibility is established. Real-time performance remains unproven. [Voice benchmark](docs/voice-pipeline-benchmark.md) · [Phase 1 feasibility summary](docs/phase-1-feasibility.md) · [Voice pipeline setup](docs/voice-pipeline.md)

## Development setup

From the repository root with Python 3.12 available:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/python -m pytest
```
