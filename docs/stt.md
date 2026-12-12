# Local speech recognition

EchoThread validates PCM WAV files and reads their duration, sample rate, and channel count in `echothread.audio.wav`. The provider-independent `SpeechRecognizer` interface returns a typed `TranscriptionResult`. `MLXWhisperRecognizer` imports MLX Whisper on demand and lets the library load and reuse the model within one process. It returns text, the model identifier, language if supplied by the provider, duration, elapsed processing time, and RTF.

The default candidate is `mlx-community/whisper-base-mlx` with English (`en`) and temperature zero. Choose another MLX Whisper repository or downloaded model directory with `--model` (Python `model=`) and another Whisper language code with `--language` (Python `language=`). Inference runs on the local machine. A repository ID can trigger a model download.

## Install

Use native arm64 Python 3.12 on Apple Silicon. MLX documents macOS 14 or newer as the minimum, and MLX Whisper 0.4.3 accepts Python 3.12. For file input, the MLX Whisper loader invokes FFmpeg on PATH to decode, downmix to mono, and resample to 16 kHz. [MLX installation](https://ml-explore.github.io/mlx/build/html/install.html) · [MLX Whisper release](https://pypi.org/project/mlx-whisper/0.4.3/) · [Audio loader source](https://github.com/ml-explore/mlx-examples/blob/main/whisper/mlx_whisper/audio.py)

From the EchoThread root, with the existing virtual environment and Homebrew:

```sh
brew install ffmpeg
.venv/bin/python -m pip install -e '.[stt,dev]'
.venv/bin/python -m pip check
```

## Prepare recordings

Record short speech clips with a local recorder, such as QuickTime Player. Use recordings you have permission to benchmark. Include representative phrases and write the transcripts by listening to each file. Store them under `recordings/`. If your recorder exports M4A, convert it to 16-bit, mono, 16 kHz PCM WAV before running EchoThread.

```sh
ffmpeg -i recordings/support.m4a -ac 1 -ar 16000 -c:a pcm_s16le recordings/support.wav
```

The validator accepts uncompressed integer PCM WAV at positive sample rates. Recordings at other rates or with multiple channels are resampled or downmixed by FFmpeg during transcription.

## Transcribe a file

```sh
.venv/bin/python scripts/benchmark_stt.py recordings/support.wav
```

The command prints JSON with the transcript and timings. Without a reference manifest, WER and CER are null.

## Benchmark with references

Save a UTF-8 JSON object in `recordings/references.json`. Each key is a WAV path relative to the manifest directory or an absolute path. Every selected WAV needs a reference when a manifest is supplied. An empty string represents an intentionally silent reference.

```json
{
  "support.wav": "I need help updating my account.",
  "billing.wav": "Please check the status of my invoice."
}
```

Download a model snapshot before benchmarking. The shell's `time` reports preparation time separately, which may include cache reuse. For a repeatable comparison, keep the same snapshot and inputs. You can pass `revision="…"` with a Hugging Face commit SHA to `snapshot_download` to fix the model version.

```sh
time .venv/bin/python -c 'from huggingface_hub import snapshot_download; snapshot_download("mlx-community/whisper-base-mlx", local_dir="models/whisper-base-mlx")'
.venv/bin/python scripts/benchmark_stt.py recordings/support.wav recordings/billing.wav \
  --manifest recordings/references.json --model models/whisper-base-mlx \
  --language en --repeat 5 --output benchmark-results/whisper-base.json
```

Each repeat processes the files in argument order. The output includes per-attempt transcripts, references, metrics or errors, plus model, runtime, and run configuration. When supplied, `--output` writes to a new file. The exit status is 1 if any transcription fails, and the report retains the failed attempts. Results and transcripts can contain sensitive local data. The standard `recordings/`, `models/`, and `benchmark-results/` directories are Git-ignored.

## Metrics and timing

- **WER** is Levenshtein edits over words divided by the reference word count.
- **CER** is Levenshtein edits over Unicode code points, including normalized spaces, divided by the reference character count.
- **Normalization** applies Unicode NFKC, case folding, removal of Unicode punctuation, and whitespace collapse. Punctuation is deleted, so `re-check` becomes `recheck`. A nonempty reference with an empty prediction scores 1. Two empty normalized strings score 0. A normalized empty reference with a nonempty prediction has an undefined rate, represented as JSON null. Insertions can make a rate exceed 1.
- **RTF** is processing time divided by original WAV duration. Values below 1 indicate that processing took less time than the recording's duration.
- **Latency** measures the provider call, including lazy imports, model initialization when applicable, FFmpeg decode, and inference. WAV validation, metric computation, and report writing are outside the timer. A local model directory excludes model download time. A Hub ID may include downloading or cache lookup in the measured interval.
- **Aggregation** reports mean, median, and nearest-rank p95 separately for the first attempt and subsequent attempts, using successful timings. A failed first attempt yields no first-call timing, and a later call may still incur initialization. The first-call sample has at most one observation per invocation. Small samples yield unstable percentiles, and repeats of the same files measure timing variability without increasing speech diversity.

The benchmark measures file transcription on one machine. It does not measure streaming, first-token latency, or conversation responsiveness. Accuracy depends on speech, noise, language, and reference quality. Preserve the model snapshot, WAVs, references, and software versions when comparing runs.

## Verify

Run the deterministic suite without MLX, FFmpeg, recordings, or network access:

```sh
.venv/bin/python -m pytest --ignore=tests/integration
```

Run the opt-in real-model test with a downloaded snapshot and a known spoken clip:

```sh
ECHOTHREAD_TEST_MODEL=models/whisper-base-mlx ECHOTHREAD_TEST_WAV=recordings/support.wav \
  .venv/bin/python -m pytest tests/integration
```
