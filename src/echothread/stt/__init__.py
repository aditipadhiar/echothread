"""Provider-independent interfaces for local speech recognition."""

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True, slots=True)
class TranscriptionResult:
    text: str
    model: str
    language: str | None
    audio_duration_seconds: float
    processing_seconds: float
    real_time_factor: float


class SpeechRecognizer(Protocol):
    def transcribe(self, path: Path) -> TranscriptionResult:
        """Transcribe a local WAV file."""
        ...


class TranscriptionError(RuntimeError):
    """The speech recognition provider could not complete transcription."""
