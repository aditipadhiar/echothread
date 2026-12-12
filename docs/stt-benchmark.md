# Whisper Base with MLX feasibility benchmark

The experiment tested whether local WAV transcription on the EchoThread development Mac was fast enough to justify using Whisper Base in the initial voice pipeline. It measured file-processing latency and agreement with manually checked references for two English support scenarios. The corrected run was recorded on 2026-12-10.

## Environment and configuration

| Item | Value |
| --- | --- |
| Hardware | Apple M1, arm64, 8 logical CPUs, 16 GB unified memory |
| OS | macOS 26.5.2 |
| Python | 3.12.14 |
| MLX | 0.32.5 |
| MLX Whisper | 0.4.3 |
| FFmpeg | 9.1 |
| Model | `mlx-community/whisper-base-mlx`, loaded from a downloaded local snapshot |
| Inference | Local file transcription, English (`en`), temperature `0.0` |

The benchmark report supplied the runtime versions and logical CPU count. The M1 chip and memory capacity come from the project’s hardware verification. The report did not capture a model revision SHA.

## Methodology

One process ran five passes over two WAVs, with support first and billing second on each pass. The first attempt includes startup costs such as lazy import and model loading. The other nine attempts are grouped as warm calls. Timings include audio decoding and inference, with WAV validation, scoring, JSON output, and the model download outside the measured interval.

Counts and timings were recomputed from the individual attempt records in the local JSON report. Warm p95 uses nearest rank, so it is the largest of the nine warm observations. WER and CER were recomputed from the stored predictions and references using [EchoThread’s normalization rules](stt.md#metrics-and-timing). The reported error rates are arithmetic means across successful attempts. Warm RTF is the mean of each warm attempt’s processing time divided by its WAV duration.

## Corrected run

| Metric | Measured result |
| --- | ---: |
| Unique WAV recordings | 2 |
| Successful attempts | 10 |
| Failed attempts | 0 |
| First-call latency | 1,821.21 ms |
| Warm attempts | 9 |
| Warm mean latency | 207.65 ms |
| Warm median latency | 202.61 ms |
| Warm p95 latency | 243.18 ms |
| Mean WER | 0.00% |
| Mean CER | 0.00% |
| Mean warm RTF | 0.03019× |

| Recording | Duration | Successful attempts | Mean WER | Mean CER |
| --- | ---: | ---: | ---: | ---: |
| Support | 5.824 s | 5 | 0.00% | 0.00% |
| Billing | 8.000 s | 5 | 0.00% | 0.00% |

Both clips matched their normalized references on every attempt. Warm processing took about 3% of the source audio duration on average. The first call took about 1.82 seconds, so model startup will matter when measuring responsiveness in a future voice pipeline. That figure comes from a single invocation, and the warm p95 is sensitive to any unusually slow call in this small sample.

## Initial experiment

| Metric | Supplied historical observation |
| --- | ---: |
| Mean WER | 14.22% |
| Mean CER | 12.04% |
| Warm mean latency | 246.13 ms |
| Warm p95 latency | 283.09 ms |

The initial run surfaced incorrect reference transcripts and an unclear billing recording. The billing recording was replaced and the references were manually corrected before the current run. The original report was removed locally, so the historical figures cannot be independently verified or reproduced from the retained evidence. The audio and labels changed between runs, which prevents attributing the accuracy gain to model optimization or treating the latency change as a controlled speedup.

## Provisional model selection

Whisper Base with MLX is the provisional STT model for EchoThread’s initial voice pipeline. It completed every corrected benchmark attempt locally on the target machine, with a warm mean of about 208 ms on these clips. This experiment supports feasibility for local file transcription. It provides no comparative evidence about other models.

## Limitations and future evaluation

Two short recordings and repeated transcriptions of each are insufficient for a production accuracy estimate. The benchmark measures complete files and excludes microphone capture, speech endpointing, and streaming or end-to-end conversation latency. Live streaming remains planned.

Future evaluation should use a larger, held-out set of independently checked transcripts across speakers, accents, background noise, clip lengths, and support vocabulary. Keep the audio and references fixed for model comparisons, record the exact model revision and environment, and report corpus-level and per-recording error rates. Collect multiple first calls from fresh processes and enough warm observations for meaningful tail estimates. Measure endpointing and time to partial and final transcripts once live audio is implemented.

## Reproduce

Use the same two local recordings, corrected reference manifest, model snapshot, and software versions listed above. The example assumes `support.wav` and `billing.wav` under `recordings/`, with the corresponding keys in `recordings/references.json`. See the [STT setup guide](stt.md) for WAV preparation and dependency setup. The benchmark CLI requires a new output filename for each run.

```sh
.venv/bin/python scripts/benchmark_stt.py recordings/support.wav recordings/billing.wav \
  --manifest recordings/references.json \
  --model models/whisper-base-mlx --language en --repeat 5 \
  --output benchmark-results/whisper-base-reproduction.json
```

Keep the WAVs, reference manifest, and raw report local. Only aggregate measurements and generic scenario labels are included here.
