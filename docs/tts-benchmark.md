# Kokoro-82M TTS feasibility benchmark

The 2026-12-10 experiment measured complete-utterance synthesis latency and WAV-writing time on the EchoThread development Mac. It evaluated whether Kokoro-82M was a viable provisional choice for the initial voice pipeline.

## Environment and configuration

| Item | Value |
| --- | --- |
| Hardware | Apple MacBook Pro M1, arm64, 16 GB unified memory |
| OS and Python | macOS 26.5.2, Python 3.12.14 |
| Model | Kokoro-82M, local v1.0 ONNX model and matching v1.0 voice pack |
| Backend | `kokoro-onnx` 0.6.1, ONNX Runtime 1.32.0 |
| Voice and language | `af_heart`, US English (`en-us`) |
| Speech speed | 1.0× |
| Output | 24 kHz mono, signed 16-bit PCM WAV |

The available ONNX execution providers were CoreMLExecutionProvider, AzureExecutionProvider, and CPUExecutionProvider. The report recorded no provider override. The provider that executed the model remains unverified.

## Methodology and timing

One process synthesized two different texts in order, repeated five times each. The first call was the startup observation. The other nine calls formed the warm group. Counts, durations, synthesis latencies, write latencies, and RTF were recomputed from the individual attempt records.

Synthesis time includes phonemization and inference, plus backend import and model initialization on the first call. The model and voice pack were already on disk. Asset checks, downloads, PCM conversion, WAV writing, and JSON reporting are outside the synthesis timer. The WAV timer covers opening, writing, and closing each output file. The warm p95 uses nearest rank, which selects the maximum of nine observations.

## Measured results

| Metric | Result |
| --- | ---: |
| Unique text samples | 2 |
| Successful attempts | 10 |
| Failed attempts | 0 |
| First-call synthesis | 1,811.31 ms |
| Warm synthesis mean | 595.52 ms |
| Warm synthesis median | 569.19 ms |
| Warm synthesis p95 | 689.92 ms |
| Warm synthesis minimum | 555.82 ms |
| Warm synthesis maximum | 689.92 ms |
| Mean warm RTF | 0.27405× |

| WAV writes | Count | Mean | Median | p95 | Range |
| --- | ---: | ---: | ---: | ---: | ---: |
| First call | 1 | 0.330 ms | — | — | — |
| Warm calls | 9 | 0.401 ms | 0.327 ms | 1.040 ms | 0.298–1.040 ms |
| All calls | 10 | 0.394 ms | 0.329 ms | 1.040 ms | 0.298–1.040 ms |

| Text sample | Warm calls | Warm mean | Warm median | Warm p95 | Mean warm audio duration |
| --- | ---: | ---: | ---: | ---: | ---: |
| Thanks for calling. How can I help? | 4 | 620.11 ms | 616.75 ms | 689.92 ms | 2.274 s |
| Your invoice is ready to review. | 5 | 575.85 ms | 564.05 ms | 609.51 ms | 2.093 s |

The first text produced longer audio and took about 44 ms longer on average in the warm group. Its warm output durations ranged from 2.267 to 2.277 seconds. The second text produced 2.093 seconds of audio on every call. With two texts, the run cannot isolate the contributions of phoneme count, output length, and runtime variability.

RTF is synthesis time divided by generated audio duration. The mean of the nine warm ratios was 0.27405×, or about 274 ms of processing per second of generated audio. This measures how quickly the backend produces complete utterances. Time to first audio and streaming latency were outside the experiment.

## Listening assessment

One listener manually evaluated the initial standalone sample, “Hello from EchoThread.” The overall rating was **3/5 — acceptable, slightly robotic**. The listener found the speech intelligible, the pronunciation of EchoThread clear, and the speaking speed comfortable. They heard no distortion, unusual background noise, missing words, or truncated words. More natural, human-like delivery was the improvement identified.

This was a subjective assessment of one sample by one listener. A formal Mean Opinion Score study and manual review of the benchmark output set remain pending.

## Provisional decision and combined feasibility

Retain Kokoro-82M with `kokoro-onnx` 0.6.1, ONNX Runtime, `af_heart`, US English, and 24 kHz mono PCM WAV for the initial voice pipeline. Local synthesis completed all ten attempts, and the standalone sample was intelligible to the listener. Broader listening and performance measurements are needed before adopting the configuration for production.

| Independently benchmarked stage | Warm mean |
| --- | ---: |
| Whisper Base with MLX STT | 207.65 ms |
| Kokoro-82M TTS | 595.52 ms |
| Arithmetic sum of the stage means | 803.17 ms |

The sum combines two independent file-based experiments. End-to-end voice pipeline latency remains unmeasured. Capture, endpointing, response generation, orchestration, playback, and other integration overhead are outside the sum. [STT benchmark](stt-benchmark.md)

## Reproduce

Use the local assets, software versions, and setup in the [TTS guide](tts.md). Run from the EchoThread root with a fresh JSON report filename.

```sh
.venv/bin/python scripts/benchmark_tts.py 'Hello from EchoThread.' --voice af_heart

.venv/bin/python scripts/benchmark_tts.py \
  'Thanks for calling. How can I help?' 'Your invoice is ready to review.' \
  --model models/kokoro-82m/kokoro-v1.0.onnx \
  --voices models/kokoro-82m/voices-v1.0.bin \
  --voice af_heart --language en-us --speed 1.0 --repeat 5 \
  --output benchmark-results/kokoro-82m-reproduction.json
```

## Limitations and future evaluation

The run has one first-call observation and nine warm measurements from two short texts. Its tail latency and listening result do not establish production performance or voice quality. Peak memory and the actual execution provider remain unverified.

Future runs should collect multiple fresh-process starts and more warm samples across sentence lengths, names, numbers, punctuation, and customer-support language. Record the actual ONNX execution provider and peak memory, including when STT and TTS are resident together. Compare voices and naturalness with a fixed text set and multiple listeners. Measure end-to-end latency after pipeline integration and time to first audio once a streaming path exists.
