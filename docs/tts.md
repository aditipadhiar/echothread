# Local text-to-speech

EchoThread uses Kokoro-82M provisionally for local, complete-utterance synthesis. `SpeechSynthesizer` accepts a typed `SynthesisRequest` and produces a `SynthesisResult` containing mono PCM samples, sample rate, frame count, duration, voice, model, latency, and real-time factor. The result can write a 16-bit PCM WAV using the Python standard library.

`KokoroSynthesizer` is the ONNX adapter. It checks for the two local assets, then imports and initializes Kokoro on the first synthesis call. The same provider instance reuses the engine for later calls. The engine factory can be injected for tests. The provider rejects empty audio, invalid or non-finite samples, and unexpected sample rates. It clips finite values outside full scale before encoding and preserves Kokoro’s native 24 kHz mono output. [Kokoro API](https://github.com/thewh1teagle/kokoro-onnx/blob/main/src/kokoro_onnx/__init__.py) · [Sample rate configuration](https://github.com/thewh1teagle/kokoro-onnx/blob/main/src/kokoro_onnx/config.py)

## Backend selection

| Question | Kokoro ONNX | Kokoro MLX |
| --- | --- | --- |
| Apple M1 and Python 3.12 | `kokoro-onnx` 0.6.1 supports Python 3.10–3.13. ONNX Runtime publishes CPython 3.12 wheels for macOS arm64. The eSpeak loader also publishes a macOS arm64 wheel. | `kokoro-mlx` documents Apple Silicon, macOS 14+, Python 3.10–3.12, and MLX 0.32.4+. EchoThread’s installed MLX 0.32.5 meets that stated minimum. |
| Dependencies | ONNX Runtime, NumPy, phonemizer, and the bundled eSpeak NG loader. The backend normally uses the CPU on macOS. WAV writing uses the standard library. | MLX, NumPy, Hugging Face Hub, Misaki English phonemization, and SoundFile. Playback has a separate optional dependency. |
| Model and offline operation | The project publishes a matched ONNX model and voice pack. EchoThread requires both files locally before initializing inference. | An MLX bf16 conversion is available. The documented quick start downloads weights on first use. An offline deployment must provision the snapshot and phonemizer assets ahead of time. |
| Memory | The selected model and voice files are listed at 310 MB and 26.9 MB on disk. Runtime memory also includes the session, activations, and audio buffers. Peak memory on the M1 is unmeasured. | Reduced-precision weights can save storage and model memory. The Metal runtime shares the machine’s unified memory with STT. Peak memory and co-resident STT/TTS usage are unmeasured. |
| Licensing | Wrapper and ONNX Runtime are MIT. The Kokoro weights are Apache-2.0, and eSpeak NG has its own GPL license. | The wrapper is MIT and the underlying Kokoro model is Apache-2.0. |
| STT coexistence | No direct MLX or Hugging Face Hub requirement. The installed NumPy 2.5.5 meets the wrapper’s declared minimum. Combined installation and live inference remain to be verified. | Shares MLX, NumPy, and Hugging Face Hub with STT. The current MLX version meets the stated minimum, but a shared runtime adds coupling when either component changes dependencies. |

The ONNX implementation is the initial choice because it has an explicit local-files API, published native wheels, and independent runtime dependencies from MLX Whisper. These checks establish documented compatibility. Live latency, audio quality, memory use, and co-resident operation still need measurement on the target M1. [Kokoro ONNX release](https://pypi.org/project/kokoro-onnx/0.6.1/) · [ONNX dependency metadata](https://github.com/thewh1teagle/kokoro-onnx/blob/main/pyproject.toml) · [ONNX Runtime wheels](https://pypi.org/project/onnxruntime/) · [eSpeak loader wheels](https://pypi.org/project/espeakng-loader/) · [ONNX Runtime license](https://github.com/microsoft/onnxruntime/blob/main/LICENSE) · [eSpeak NG license](https://github.com/espeak-ng/espeak-ng/blob/master/COPYING)

The compared MLX implementation and its model are documented separately. [Kokoro MLX](https://github.com/gabrimatic/kokoro-mlx) · [MLX dependency metadata](https://github.com/gabrimatic/kokoro-mlx/blob/main/pyproject.toml) · [MLX model files](https://huggingface.co/mlx-community/Kokoro-82M-bf16/tree/main) · [Original Kokoro model and license](https://huggingface.co/hexgrad/Kokoro-82M)

## Install and acquire the model

Use the existing native arm64 Python 3.12 virtual environment. The `tts` extra is optional. FFmpeg and a system eSpeak installation are unnecessary for the standard TTS path when the bundled eSpeak library loads successfully.

Run from the EchoThread root in your Mac terminal. The download commands use the upstream release assets for the v1.0 model and voice pack. [Upstream model assets and SHA-256 hashes](https://github.com/thewh1teagle/kokoro-onnx/releases/expanded_assets/model-files-v1.1)

```sh
.venv/bin/python -m pip install -e '.[stt,tts,dev]'
.venv/bin/python -m pip check

mkdir -p models/kokoro-82m
curl -fL --retry 2 -o models/kokoro-82m/kokoro-v1.0.onnx \
  https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/kokoro-v1.0.onnx
curl -fL --retry 2 -o models/kokoro-82m/voices-v1.0.bin \
  https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/voices-v1.0.bin
```

## Synthesize and benchmark

The default voice is `af_heart`, with US English phonemization and speed `1.0`. Use `--voice` for a voice available in the pack, `--language` for its matching phonemizer language (for example `en-gb` for a British English voice), and `--speed` for values from `0.5` through `2.0`. Use `--model` and `--voices` for alternate local files. When `--voices` is omitted, the CLI looks for `voices-v1.0.bin` beside the model. [Kokoro voice catalog](https://huggingface.co/hexgrad/Kokoro-82M/blob/main/VOICES.md)

```sh
.venv/bin/python scripts/benchmark_tts.py 'Hello from EchoThread.' --voice af_heart

.venv/bin/python scripts/benchmark_tts.py \
  'Thanks for calling. How can I help?' \
  'Your invoice is ready to review.' \
  --model models/kokoro-82m/kokoro-v1.0.onnx --voice af_heart \
  --language en-us --speed 1.0 --repeat 5 \
  --output benchmark-results/kokoro-82m.json
```

Each run writes WAV files in a new subdirectory under `artifacts/tts/` by default. The CLI prints JSON when `--output` is omitted. When an output file is specified, use a fresh filename for each run. The report includes input text, local asset paths, attempt outcomes, duration, RTF, and separate synthesis and WAV timings. Keep generated files and raw reports under the ignored `artifacts/`, `models/`, and `benchmark-results/` directories.

Synthesis latency starts after the local asset check and ends when the backend returns audio. It includes phonemization and inference, plus import and engine initialization on the first call that loads the model. PCM validation and conversion happen outside that timer. WAV-write time measures opening, writing, and closing the file separately. Model acquisition occurs before the run.

RTF divides synthesis time by audio duration. The report gives the first attempt’s latency and the mean, median, and nearest-rank p95 of subsequent attempts that produced audio. A WAV-write failure is counted as a failed attempt and retains any synthesis measurement. A failed first attempt can leave startup costs in a subsequent attempt. With few trials, p95 is sensitive to the slowest runs. These measurements cover complete utterances. Streaming and time to first audio remain outside this milestone.

## Tests

Run the deterministic STT and TTS suite:

```sh
.venv/bin/python -m pytest --ignore=tests/integration
```

After installation and model acquisition, run the optional real-model smoke test:

```sh
ECHOTHREAD_TEST_KOKORO_MODEL=models/kokoro-82m/kokoro-v1.0.onnx \
  .venv/bin/python -m pytest tests/integration/test_kokoro.py
```

The initial M1 feasibility run completed all ten synthesis attempts. The deterministic suite tests WAV output and failure handling through synthetic samples and an injected backend. [TTS benchmark results](tts-benchmark.md)
