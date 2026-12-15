# Voice activity detection

Phase 2.2 adds a local, stateful window classifier. The `VoiceActivityDetector` interface takes sample-aligned windows and returns a probability, speech classification, sequence, audio-relative start and end times, and inference duration. The ONNX adapter accepts an injected session factory and loads the file on the first detection or an explicit setup call. Importing the package loads no model and opens no microphone.

## Model and runtime

EchoThread uses the official MIT-licensed **Silero VAD v6.2** `silero_vad.onnx` artifact. It runs locally with ONNX Runtime's CPU execution provider. ONNX Runtime 1.32.0 was importable in the existing Python 3.12.14 arm64 environment and reported CPU support. The `vad` extra declares ONNX Runtime and NumPy, already used by Phase 1. The adapter uses the model directly and adds no PyTorch dependency. [Official artifact](https://github.com/snakers4/silero-vad/blob/v6.2/src/silero_vad/data/silero_vad.onnx) · [Tagged wrapper source](https://github.com/snakers4/silero-vad/blob/v6.2/src/silero_vad/utils_vad.py) · [License](https://github.com/snakers4/silero-vad/blob/v6.2/LICENSE)

The upstream wrapper supports 8 kHz (256 new samples and 32 context samples) and 16 kHz (512 new samples and 64 context samples) for this artifact. This adapter accepts **only 16 kHz mono signed 16-bit PCM**. Each inference covers 512 new samples (32 ms) and prepends the previous 64 samples (4 ms). The `input` tensor is float32 with shape `(1, 576)`, the `state` tensor is float32 with shape `(2, 1, 128)`, and `sr` is a scalar int64 with value 16000. PCM is normalized by dividing signed samples by 32768. The session returns a probability and the next recurrent state in the order used by the official wrapper. The adapter checks for one finite probability in [0, 1] and a correctly shaped, finite float32 recurrent state. A window is speech when its probability meets or exceeds the threshold, default 0.5.

## Adaptation and state

At 16 kHz, a 20 ms frame contains 320 samples. The accumulator retains residual samples until 512 are available and preserves their original ordering. Audio-relative timestamps come from integer sample indices measured from the start of the stream. Callback receipt time is not audio time. A final incomplete window is left unclassified, and its sample count is reported. No padding is applied.

The accumulator rejects missing, duplicate, or out-of-order frame indices and requires reset before accepting another stream. The detector separately checks window order and sample offsets. The live diagnostic also stops on reported queue drops or PortAudio overflows, which may otherwise be invisible in sequence numbers. Each stream needs its own accumulator and detector state. Reset clears pending audio, sequence positions, recurrent state, and context while retaining an initialized inference session. The benchmark resets per file and repeat.

## Install and acquire

From the EchoThread root in a regular Mac terminal:

```sh
.venv/bin/python -m pip install -e '.[vad,audio]'
.venv/bin/python -m pip check
mkdir -p models/silero-vad-v6.2
curl -fL --retry 2 \
  -o models/silero-vad-v6.2/silero_vad.onnx \
  https://raw.githubusercontent.com/snakers4/silero-vad/v6.2/src/silero_vad/data/silero_vad.onnx
```

Use `.[vad]` for file benchmarking alone. Once the model is present, inference works offline. The retained WAV benchmark verified real-model inference with ONNX Runtime 1.32.0 on the CPU. [Benchmark results](vad-benchmark.md)

## Benchmark

```sh
.venv/bin/python scripts/benchmark_vad.py \
  recordings/audio-engine-smoke.wav recordings/support.wav \
  --model models/silero-vad-v6.2/silero_vad.onnx \
  --threshold 0.5 --repeat 3 --output benchmark-results/silero-vad.json
```

Supply 16 kHz mono PCM16 WAVs. Convert other formats explicitly before benchmarking. For example, use `ffmpeg -i recordings/source.wav -ac 1 -ar 16000 -c:a pcm_s16le recordings/vad-input.wav`. Reports use fresh filenames and include errors as well as successful results. Omit `--output` for JSON on stdout.

Session initialization has its own timer and is outside each attempt. Window latency times only the ONNX session call. The summary uses the first validated inference result and mean, median, and nearest-rank p95 of subsequent validated results. A failed attempt can still contribute already validated windows. Per-file total time includes state reset, WAV reading and validation, adaptation, inference, and final sample accounting. RTF divides that total by source duration, including any short unclassified tail. Speech counts describe model classifications. No reference labels or detection accuracy metrics are collected.

## Live diagnostic

```sh
.venv/bin/python scripts/audio_devices.py
.venv/bin/python scripts/run_live_vad.py \
  --model models/silero-vad-v6.2/silero_vad.onnx --seconds 5 --threshold 0.5
```

Use `--device INDEX` to select an input that accepts 16 kHz mono. Devices that reject the format fail explicitly. The diagnostic requests capture in 20 ms blocks and does not apply per-frame resampling. It prints probability and speech classification for each complete window and reports frame, window, overflow, and trailing-sample counts. Inference and printing run on the consumer thread outside the microphone callback. Ctrl+C closes the capture stream. The diagnostic saves no audio and invokes no speech recognition, language model, or speech synthesis. [Audio devices and microphone permissions](audio-engine.md)

## Validation and limits

```sh
.venv/bin/python -m pytest --ignore=tests/integration
ECHOTHREAD_TEST_VAD_MODEL=models/silero-vad-v6.2/silero_vad.onnx \
  .venv/bin/python -m pytest tests/integration/test_silero_vad.py
```

Deterministic tests use mocked inference and microphone streams. The opt-in model test uses synthetic silence and requires a downloaded artifact. Phase 2.2 is complete. Real-model WAV inference and live microphone VAD were verified, with consistent sample accounting. Endpoint detection, utterance segmentation, incremental transcription, interruption handling, and full-duplex audio remain unimplemented. Real-time conversational latency and formal VAD accuracy remain unmeasured. [Benchmark and live validation](vad-benchmark.md)
