"""Typed interfaces for stateful voice activity detection."""

from dataclasses import dataclass
from typing import Protocol

from echothread.audio import PCM


class VADError(RuntimeError):
    """Voice activity detection could not continue."""


class VADInputError(VADError):
    """Invalid audio or window metadata."""


class VADDiscontinuityError(VADInputError):
    """Audio continuity was lost. Explicitly reset before starting a new stream."""


class VADModelError(VADError):
    """The local model could not be loaded or returned invalid results."""


@dataclass(frozen=True, slots=True)
class VADConfig:
    threshold: float = 0.5

    def __post_init__(self) -> None:
        if type(self.threshold) not in (int, float) or not 0 <= self.threshold <= 1:
            raise ValueError("Speech threshold must be a finite number between 0 and 1.")


@dataclass(frozen=True, slots=True)
class VADWindow:
    sequence: int
    start_sample: int
    pcm: PCM

    @property
    def start_seconds(self) -> float:
        return self.start_sample / self.pcm.format.sample_rate

    @property
    def end_seconds(self) -> float:
        return (self.start_sample + self.pcm.frame_count) / self.pcm.format.sample_rate


@dataclass(frozen=True, slots=True)
class Detection:
    sequence: int
    start_seconds: float
    end_seconds: float
    probability: float
    is_speech: bool
    inference_seconds: float


class VoiceActivityDetector(Protocol):
    def detect(self, window: VADWindow) -> Detection: ...
    def reset(self) -> None: ...
