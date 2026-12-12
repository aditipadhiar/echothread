# Phase 1 feasibility summary

Phase 1 is complete. EchoThread established functional feasibility for local, sequential WAV-to-WAV voice processing on an Apple M1 MacBook Pro with 16 GB unified memory. Real-time performance feasibility remains unproven. The integrated implementation is retained as the unoptimized baseline.

| Milestone | Outcome |
| --- | --- |
| 1.1 Hardware and environment assessment | Established the Apple M1 arm64, 16 GB unified-memory development target with native Python 3.12 and local Ollama. |
| 1.2 Technology selection | Selected local-first candidates for incremental testing, with provider interfaces separating model choices from pipeline code. |
| 1.3 Repository initialization | Established the independent Git workspace, Python virtual environment, src layout, optional dependency groups as needed, and deterministic testing foundation. |
| 1.4 Speech-to-text | Whisper Base with MLX completed 10/10 retained attempts across two recordings. Warm mean was 207.65 ms, with 0% WER and CER on those corrected references. [Report](stt-benchmark.md) |
| 1.5 Text-to-speech | Kokoro-82M with ONNX Runtime and `af_heart` completed 10/10 attempts across two texts. Warm synthesis averaged 595.52 ms. The standalone listening assessment was 3/5 from one listener on one sample. [Report](tts-benchmark.md) |
| 1.6 Local LLM | Ollama completed 48/48 attempts. Llama and Qwen scored 50% and 75% on repeated objective cases, and both failed the arithmetic scenario. Subsequent mean TTFT was 203.24 ms and 460.03 ms, respectively. [Report](llm-benchmark.md) |
| 1.7 Integrated voice pipeline | Completed 10/10 executions with validated WAVs. Subsequent mean was 7,622.54 ms and p95 was 7,889.44 ms, missing targets below 2 and 3 seconds. [Report](voice-pipeline-benchmark.md) |

## Provisional decisions

Retain Whisper Base with MLX for STT and Kokoro-82M with ONNX Runtime and `af_heart` for TTS. Use Llama 3.2 provisionally for latency-sensitive conversation. Keep Qwen 2.5 as a candidate for structured tasks, pending broader evaluation. Use deterministic business tools for calculations when that layer is built.

## Unresolved engineering risks

- **Latency and interaction.** Sequential latency exceeds the targets. Streaming feasibility, time to first audio, and interruption handling remain unverified.
- **Model quality.** Objective correctness and capability awareness require broader evaluation on held-out recordings, prompts, and support scenarios.
- **Resource and execution behavior.** Peak unified-memory usage, simultaneous model residency, and execution-provider optimization remain unverified.
- **Workflow behavior.** Model routing, tool calling, and agentic orchestration remain unimplemented or unevaluated.
