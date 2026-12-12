"""Validation and metadata for local PCM WAV recordings."""

import stat
import wave
from dataclasses import dataclass
from pathlib import Path


class AudioValidationError(ValueError):
    """An audio file cannot be used for transcription."""


@dataclass(frozen=True, slots=True)
class AudioMetadata:
    duration_seconds: float
    sample_rate: int
    channels: int


def inspect_wav(path: Path) -> AudioMetadata:
    """Validate a PCM WAV and return metadata without loading it into memory."""
    try:
        if not stat.S_ISREG(path.stat().st_mode):
            raise AudioValidationError(f"{path}: select a regular local WAV file.")
        if path.suffix.lower() != ".wav":
            raise AudioValidationError(f"{path}: unsupported extension. Export a PCM WAV file.")
        with path.open("rb") as source:
            file_size = source.seek(0, 2)
            if not file_size:
                raise AudioValidationError(f"{path}: file is empty. Export the recording again.")
            source.seek(0)
            with wave.open(source, "rb") as recording:
                sample_rate = recording.getframerate()
                channels = recording.getnchannels()
                frames = recording.getnframes()
                if sample_rate <= 0:
                    raise AudioValidationError(f"{path}: invalid sample rate. Export at 16000 Hz.")
                if frames == 0:
                    raise AudioValidationError(f"{path}: WAV contains no complete audio frames.")
                frame_size = channels * recording.getsampwidth()
                remaining = frames
                while remaining:
                    count = min(remaining, 16384)
                    if len(recording.readframes(count)) != count * frame_size:
                        raise EOFError("truncated PCM data")
                    remaining -= count
                if recording.readframes(1):
                    raise EOFError("incomplete PCM frame")
    except FileNotFoundError as exc:
        raise AudioValidationError(f"{path}: file is missing. Check the path.") from exc
    except (OSError, EOFError, wave.Error) as exc:
        raise AudioValidationError(
            f"{path}: {exc or 'unexpected end of file'}. Export a valid uncompressed PCM WAV."
        ) from exc
    return AudioMetadata(frames / sample_rate, sample_rate, channels)
