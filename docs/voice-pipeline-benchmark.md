# Integrated voice pipeline benchmark

Phase 1.7 verified local, sequential WAV-to-WAV processing on an Apple M1 MacBook Pro with 16 GB unified memory. The December 11, 2026 benchmark used macOS 26.5.2 (arm64), Python 3.12.14, MLX Whisper 0.4.3, Ollama 0.32.15, Kokoro ONNX 0.6.1, ONNX Runtime 1.32.0, and FFmpeg 9.1.

Whisper Base ran from a local MLX snapshot in English. The LLM was `llama3.2:latest` (GGUF Q4_K_M), with streaming text, temperature 0, context length 4096, a 128-token output limit, a 120-second socket inactivity timeout, and five-minute keep-alive. Kokoro-82M used `af_heart` at 1.0× in US English and wrote 24 kHz mono PCM WAV. See the [pipeline guide](voice-pipeline.md) for stage boundaries and the system prompt.

## Method and acceptance criteria

The retained single-run report records a standalone support turn. The separate benchmark used the support and billing recordings, in that order, across five passes in one process with reused providers. Metrics below were recomputed from individual results. First-observed describes attempt order. Subsequent calls may reuse models, but residency was not controlled. The nearest-rank p95 selects the largest of nine subsequent observations. WER and CER were recomputed against the retained references using the existing normalization. Each reported output WAV was inspected on disk and its format and duration checked against the report.

| Criterion | Result | Outcome |
| --- | --- | --- |
| Process two recordings five times each | 10 successful, 0 failed, 10 distinct validated output WAVs | Met |
| Transcribe the retained recordings correctly | 0% WER and 0% CER on every attempt | Met on these recordings |
| Subsequent mean below 2 seconds | 7,622.54 ms | Missed |
| Subsequent p95 below 3 seconds | 7,889.44 ms | Missed |

## First live execution and repeated benchmark

The standalone support execution completed in **15,934.26 ms**. Its STT, LLM, and TTS stages took 2,670.34, 6,618.51, and 6,642.08 ms. LLM first visible text arrived after 3,980.18 ms, including a reported model load of 3,125.01 ms. The validated reply WAV was 7.531 s long.

| Recording | Input | Output | Attempts | First-observed total | Subsequent mean / median / p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Support | 5.824 s | 7.531 s | 5 | 15,356.15 ms | 7,590.14 / 7,589.24 / 7,618.49 ms (4) |
| Billing | 8.000 s | 7.425 s | 5 | — | 7,648.45 / 7,643.52 / 7,889.44 ms (5) |
| Combined | — | — | 10 | 15,356.15 ms | 7,622.54 / 7,605.58 / 7,889.44 ms (9) |

Including the first attempt, support averaged 9,143.35 ms across its five repetitions. Billing followed support on the first pass, so all billing calls belong to the subsequent group.

## Stage timing

Stage share is the subsequent mean stage time divided by the subsequent mean pipeline total. The total spans input validation through publication and cleanup. Overhead is the difference between the total and the sum of nonoverlapping stage intervals. CLI setup and report generation are outside this total.

| Pipeline stage | First observed (ms) | Subsequent mean (ms) | Median (ms) | p95 (ms) | Share |
| --- | ---: | ---: | ---: | ---: | ---: |
| Input validation | 0.913 | 1.248 | 1.031 | 2.380 | 0.016% |
| STT | 2,464.987 | 250.115 | 226.313 | 430.359 | 3.281% |
| Transcript validation | 0.012 | 0.019 | 0.018 | 0.022 | <0.001% |
| LLM | 6,197.229 | 2,891.071 | 2,868.460 | 3,117.458 | 37.928% |
| Response validation | 0.012 | 0.004 | 0.004 | 0.006 | <0.001% |
| TTS | 6,691.012 | 4,478.025 | 4,483.535 | 4,553.534 | 58.747% |
| WAV write | 0.668 | 0.951 | 0.703 | 1.580 | 0.012% |
| Output validation | 0.431 | 0.332 | 0.244 | 0.525 | 0.004% |
| Output publish | 0.420 | 0.444 | 0.444 | 0.486 | 0.006% |
| Unattributed overhead | 0.466 | 0.328 | 0.327 | 0.350 | 0.004% |

The subsequent mean STT, LLM, and TTS stages were **250.11 ms**, **2,891.07 ms**, and **4,478.02 ms**. LLM and TTS together account for approximately **97%** of total processing time.

| Provider metric | First observed | Subsequent mean | Median | p95 |
| --- | ---: | ---: | ---: | ---: |
| STT processing (ms) | 2,464.80 | 249.90 | 226.08 | 430.12 |
| LLM time to first visible text (ms) | 3,536.61 | 186.96 | 166.98 | 321.96 |
| LLM complete response (ms) | 6,196.25 | 2,890.74 | 2,868.15 | 3,117.10 |
| Ollama model load (ms) | 2,628.72 | 3.17 | 3.15 | 3.69 |
| LLM generation throughput (tokens/s) | 13.53 | 12.94 | 13.33 | 13.55 |
| TTS synthesis (ms) | 6,314.74 | 4,105.48 | 4,108.96 | 4,175.85 |
| TTS real-time factor | 0.8385× | 0.5494× | 0.5473× | 0.5610× |
| Output audio duration (s) | 7.531 | 7.472 | 7.425 | 7.531 |

Provider timings are nested within pipeline stages. Ollama load time is server-reported, and throughput is calculated per attempt from reported generated token count and generation duration. TTS RTF divides backend synthesis time by generated audio duration before averaging. The pipeline waits for the complete LLM reply before synthesis, so LLM first text is not time to first audio.

## Comparison with standalone measurements

The prior **1,654.72 ms** estimate summed the standalone Whisper, Llama, and Kokoro means of 207.65, 851.55, and 595.52 ms. The measured integrated subsequent mean was **7,622.54 ms**, about 4.6 times that estimate. The standalone Llama benchmark used mixed support and structured tasks and averaged 17.22 generated tokens per subsequent reply. The integrated replies used 34 or 36 tokens. The standalone TTS samples generated roughly 2.1–2.3 seconds of audio, while the integrated replies were about 7.4–7.5 seconds. The timing boundaries and operating conditions also differ. These measurements do not isolate a causal effect from integration or memory pressure. [STT benchmark](stt-benchmark.md) · [LLM benchmark](llm-benchmark.md) · [TTS benchmark](tts-benchmark.md)

## Response quality

Both transcripts matched their normalized references on every attempt. The generated text was identical across five repetitions of each recording. Both replies asked for a relevant order number or purchase date, supplied no fabricated order details, and made no claim of an executed refund or order change. Phrasing about looking into the matter implied an investigation capability the baseline lacks. Both replies could be shorter. The billing reply asked for purchase details but insufficiently acknowledged the duplicate charge that prompted the request.

One listener reported that the first integrated support response was clear and understandable, and that the selected billing response was clear, natural, and comfortable to listen to. These observations cover selected samples. No formal MOS study or listening review of all generated WAVs was performed.

## Resource observations

The following terminal snapshots were supplied by the user. The second was collected several hours after the benchmark.

| System-wide observation | Pre-execution | Delayed |
| --- | ---: | ---: |
| Unified memory | 16 GB | 16 GB |
| Reported memory free percentage | 72% | 70% |
| Allocated swap | 4,096.00 MB | 4,096.00 MB |
| Used swap | 3,512.31 MB | 3,496.31 MB |
| Free swap | 583.69 MB | 599.69 MB |
| Cumulative swapins | 1,473,612 | 1,473,790 |
| Cumulative swapouts | 2,125,492 | 2,125,492 |
| Throttled pages | 0 | 0 |
| Ollama loaded models | None | None |

Significant swap use preceded execution. Used swap was 16 MB lower in the delayed snapshot, and cumulative swapouts did not increase. These snapshots neither establish peak memory nor support attributing changes to EchoThread. The empty delayed Ollama inventory is consistent with five-minute keep-alive. It does not establish which models were resident during inference. The reported system-wide memory free percentage should not be read as literal unused physical RAM.

## Reproduce

Use the existing local model snapshots, recordings, and corrected manifest with the local Ollama server running. Use fresh output names.

```sh
mkdir -p artifacts/voice-pipeline
.venv/bin/python scripts/run_voice_pipeline.py \
  recordings/support.wav artifacts/voice-pipeline/support-reproduction.wav \
  --llm-model llama3.2:latest --report benchmark-results/voice-first-reproduction.json
.venv/bin/python scripts/benchmark_voice_pipeline.py \
  recordings/support.wav recordings/billing.wav \
  --manifest recordings/references.json --repeat 5 \
  --llm-model llama3.2:latest --output benchmark-results/voice-llama-reproduction.json
```

## Engineering conclusion

The unoptimized sequential baseline establishes functional local WAV-to-WAV feasibility for these two recordings. Repeated timing on two clips provides limited evidence about general performance and response quality. Both latency targets were missed, and streaming, playback latency, and time to first audio remain unmeasured.
