# Phase 2.2 VAD validation

Phase 2.2 is complete. The retained WAV benchmark verifies local Silero inference. The user separately verified live microphone classification of speech and silence.

## Environment and method

The test machine was an Apple M1 MacBook Pro with 16 GB unified memory, arm64 macOS 26.5.2, and Python 3.12.14. The report recorded ONNX Runtime 1.32.0 and `CPUExecutionProvider`. The live diagnostic uses the existing sounddevice 0.5.6 and PortAudio V19.7.0-devel audio stack. The model was the official MIT-licensed Silero VAD v6.2 ONNX artifact. [Official artifact](https://github.com/snakers4/silero-vad/blob/v6.2/src/silero_vad/data/silero_vad.onnx) · [License](https://github.com/snakers4/silero-vad/blob/v6.2/LICENSE)

The benchmark processed two 16 kHz mono PCM16 recordings three times each at threshold 0.5. Each inference used 512 new samples and 64 context samples. The session was created once, with recurrent state and context reset for each attempt. All metrics below were checked against individual attempt records and WAV headers where applicable. Session initialization is a single separately recorded measurement.

## Retained WAV benchmark

| Metric | Verified result |
| --- | ---: |
| Unique recordings / repeats per recording | 2 / 3 |
| Successful / failed attempts | 6 / 0 |
| Total / speech / non-speech windows | 1,014 / 699 / 315 |
| Session initialization | 214.33 ms |
| First-observed inference | 2.085 ms |
| Subsequent mean / median / p95 | 0.171 / 0.169 / 0.176 ms |
| Total processing | 199.22 ms |
| Total source duration including repeats | 32.472 s |
| Aggregate real-time factor | 0.006135× |
| Probability range | 0.001670–0.999994 |

The recomputed values matched the report and supplied expectations at the stated precision. Window latency times only the ONNX call. The first result and 1,013 subsequent results were evaluated in recorded order. The p95 uses nearest rank. Total processing sums attempt durations, including reset, WAV validation and loading, frame adaptation, inference, and tail accounting. Session initialization and report writing are outside that sum. Aggregate RTF divides summed processing time by summed source duration, including unclassified tails.

| Recording | Source samples / duration per repeat | Windows per repeat | Speech / non-speech per repeat | Unclassified tail per repeat | Probability range | Processing total (3 repeats) | RTF |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `audio-engine-smoke.wav` | 80,000 / 5.000 s | 156 | 106 / 50 | 128 samples (8 ms) | 0.001670–0.999994 | 93.31 ms | 0.006221× |
| `support.wav` | 93,184 / 5.824 s | 182 | 127 / 55 | 0 | 0.001670–0.999988 | 105.91 ms | 0.006061× |

All attempts had contiguous zero-based sequences and 32 ms sample-aligned windows. Probabilities and classifications matched exactly across the three repeats of each file. The first file accounts for 79,872 classified samples plus 128 trailing samples per attempt. The second accounts for 93,184 classified samples with no tail. Across all attempts, 519,168 classified samples plus 384 trailing samples account for all 519,552 source samples. Repeating the same files measures consistency on those inputs. It supplies no additional independent speech samples.

## Live microphone validation

The user ran `.venv/bin/python scripts/run_live_vad.py --seconds 5 --threshold 0.5` and supplied these terminal counts:

| Reported metric | Count |
| --- | ---: |
| Consumed frames / backend blocks | 250 / 250 |
| Total / speech / non-speech windows | 156 / 64 / 92 |
| Trailing unclassified samples | 128 |
| Queue drops / device overflows | 0 / 0 |

The following durations are **derived** from the counts and implementation settings, using 16,000 samples per second. They describe audio coverage and classifications.

| Derived coverage | Calculation | Duration |
| --- | --- | ---: |
| Captured | 250 × 320 = 80,000 samples | 5.000 s |
| Classified | 156 × 512 = 79,872 samples | 4.992 s |
| Speech-classified | 64 × 512 = 32,768 samples | 2.048 s |
| Non-speech-classified | 92 × 512 = 47,104 samples | 2.944 s |
| Unclassified | 80,000 − 79,872 = 128 samples | 8 ms |

The user observed that initial silence classified as non-speech, the spoken sentence classified as speech, final silence classified as non-speech, and the diagnostic completed without errors. This is subjective functional validation. Precise speech transition timestamps, live inference latency, and formal detection accuracy were not measured.

## Acceptance criteria

| Criterion | Outcome |
| --- | --- |
| Run local inference on retained WAV inputs | Passed, 6/6 attempts |
| Preserve window order and account for every input sample | Passed on both WAVs and consistent with the reported live counters |
| Exercise speech and silence classification on the microphone | Passed in the user-observed diagnostic |
| Complete the live run without reported capture loss | Passed, zero queue drops and device overflows in the supplied summary |

## Reproduce

Use the installed model and the existing input files. Choose a fresh report path. The live diagnostic saves no microphone audio. [Installation and model acquisition](vad.md)

```sh
.venv/bin/python scripts/benchmark_vad.py \
  recordings/audio-engine-smoke.wav recordings/support.wav \
  --threshold 0.5 --repeat 3 --output benchmark-results/silero-vad-reproduction.json

.venv/bin/python scripts/run_live_vad.py --seconds 5 --threshold 0.5
```

## Limitations

The benchmark has two unique recordings and no reference speech labels. The proportion of windows classified as speech does not measure detection accuracy. The provisional setup remains Silero v6.2 on ONNX Runtime CPU with 16 kHz mono PCM16, 512 new samples and 64 context samples per inference, and configurable threshold 0.5 by default. Endpoint detection, utterance segmentation, incremental transcription, interruption handling, and full-duplex audio remain unimplemented. Real-time conversational latency remains unmeasured.
