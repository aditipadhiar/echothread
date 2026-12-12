"""MLX Whisper adapter for local file transcription."""

import shutil
from pathlib import Path
from time import perf_counter

from echothread.audio.wav import inspect_wav
from echothread.evaluation.metrics import real_time_factor
from echothread.stt import TranscriptionError, TranscriptionResult

DEFAULT_MODEL = "mlx-community/whisper-base-mlx"
DEFAULT_LANGUAGE = "en"


class MLXWhisperRecognizer:
    def __init__(self, model: str = DEFAULT_MODEL, language: str = DEFAULT_LANGUAGE) -> None:
        self.model = model
        self.language = language

    def transcribe(self, path: Path) -> TranscriptionResult:
        audio = inspect_wav(path)
        if shutil.which("ffmpeg") is None:
            raise TranscriptionError("FFmpeg is required on PATH. On macOS, run brew install ffmpeg.")

        started = perf_counter()
        try:
            import mlx_whisper
        except (ImportError, OSError) as exc:
            raise TranscriptionError(
                f"Could not load MLX Whisper. Install the stt extra with native arm64 Python. {exc}"
            ) from exc

        try:
            response = mlx_whisper.transcribe(
                str(path.resolve()),
                path_or_hf_repo=self.model,
                language=self.language,
                task="transcribe",
                temperature=0.0,
                verbose=None,
            )
            text = response["text"].strip()
            language = response.get("language")
        except Exception as exc:
            raise TranscriptionError(f"MLX Whisper failed for {path} with {self.model}: {exc}") from exc

        elapsed = perf_counter() - started
        return TranscriptionResult(
            text=text,
            model=self.model,
            language=language,
            audio_duration_seconds=audio.duration_seconds,
            processing_seconds=elapsed,
            real_time_factor=real_time_factor(elapsed, audio.duration_seconds),
        )
