"""Provider-independent interfaces for local text-to-speech."""

import math
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from echothread.evaluation.metrics import real_time_factor


class SynthesisError(RuntimeError):
    """A synthesis provider could not produce usable audio."""


@dataclass(frozen=True, slots=True)
class SynthesisRequest:
    text: str
    voice: str
    speed: float = 1.0
    language: str = "en-us"

    def __post_init__(self) -> None:
        for name, value in (("Text", self.text), ("Voice", self.voice), ("Language", self.language)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonempty string.")
        if isinstance(self.speed, bool) or not math.isfinite(self.speed) or self.speed <= 0:
            raise ValueError("Speed must be a finite positive number.")


@dataclass(frozen=True, slots=True)
class SynthesisResult:
    """Mono, little-endian signed 16-bit PCM and synthesis metadata."""

    pcm16: bytes
    sample_rate: int
    model: str
    voice: str
    synthesis_seconds: float

    def __post_init__(self) -> None:
        if not self.pcm16 or len(self.pcm16) % 2:
            raise ValueError("Audio must contain at least one complete 16-bit PCM frame.")
        if type(self.sample_rate) is not int or self.sample_rate <= 0:
            raise ValueError("Sample rate must be a positive integer.")
        if not math.isfinite(self.synthesis_seconds) or self.synthesis_seconds < 0:
            raise ValueError("Synthesis time must be finite and nonnegative.")

    @property
    def channels(self) -> int:
        return 1

    @property
    def frame_count(self) -> int:
        return len(self.pcm16) // 2

    @property
    def audio_duration_seconds(self) -> float:
        return self.frame_count / self.sample_rate

    @property
    def real_time_factor(self) -> float:
        return real_time_factor(self.synthesis_seconds, self.audio_duration_seconds)

    def write_wav(self, path: Path) -> None:
        """Write a new mono PCM WAV. The parent directory must exist."""
        with path.open("xb") as destination, wave.open(destination, "wb") as wav:
            wav.setnchannels(self.channels)
            wav.setsampwidth(2)
            wav.setframerate(self.sample_rate)
            wav.writeframes(self.pcm16)


class SpeechSynthesizer(Protocol):
    def synthesize(self, request: SynthesisRequest) -> SynthesisResult:
        """Synthesize a complete utterance."""
        ...
