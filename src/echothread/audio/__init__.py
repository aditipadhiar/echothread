"""Backend-independent audio types and interfaces."""

from dataclasses import dataclass
from typing import Literal, Protocol

Direction = Literal["input", "output"]


class AudioError(RuntimeError):
    """Live audio operation failed."""


class AudioDeviceError(AudioError):
    """Device unavailable or incompatible with the requested PCM format."""


class AudioStreamError(AudioError):
    """Capture or playback could not complete."""


@dataclass(frozen=True, slots=True)
class PCMFormat:
    sample_rate: int
    channels: int = 1

    def __post_init__(self) -> None:
        if type(self.sample_rate) is not int or self.sample_rate <= 0:
            raise ValueError("Sample rate must be a positive integer.")
        if type(self.channels) is not int or self.channels not in (1, 2):
            raise ValueError("PCM supports one or two channels.")

    @property
    def frame_bytes(self) -> int:
        return 2 * self.channels


@dataclass(frozen=True, slots=True)
class PCM:
    data: bytes
    format: PCMFormat

    def __post_init__(self) -> None:
        if self.frame_count == 0 or len(self.data) % self.format.frame_bytes:
            raise ValueError("PCM needs at least one complete signed 16-bit sample frame.")

    @property
    def frame_count(self) -> int:
        return len(self.data) // self.format.frame_bytes

    @property
    def duration_seconds(self) -> float:
        return self.frame_count / self.format.sample_rate


@dataclass(frozen=True, slots=True)
class CaptureConfig:
    sample_rate: int | None = None
    frame_ms: int = 20
    buffer_frames: int = 50
    device: int | None = None

    def __post_init__(self) -> None:
        for name, value in (("Frame milliseconds", self.frame_ms), ("Buffer capacity", self.buffer_frames)):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")
        if self.sample_rate is not None:
            self.block_size(PCMFormat(self.sample_rate))
        if self.device is not None and (type(self.device) is not int or self.device < 0):
            raise ValueError("Device index must be a nonnegative integer.")

    def block_size(self, format: PCMFormat) -> int:
        samples, remainder = divmod(format.sample_rate * self.frame_ms, 1000)
        if remainder or not samples:
            raise ValueError("Frame duration must resolve to a whole, positive number of samples.")
        return samples


@dataclass(frozen=True, slots=True)
class AudioDevice:
    index: int
    name: str
    host_api: str
    input_channels: int
    output_channels: int
    default_sample_rate: float
    default_input: bool
    default_output: bool


@dataclass(frozen=True, slots=True)
class AudioFrame:
    sequence: int
    received_monotonic: float
    pcm: PCM


@dataclass(frozen=True, slots=True)
class CaptureStats:
    received_blocks: int
    dropped_blocks: int
    device_overflows: int


@dataclass(frozen=True, slots=True)
class PlaybackResult:
    completed: bool
    underflows: int


class AudioCapture(Protocol):
    @property
    def stats(self) -> CaptureStats: ...

    def start(self) -> PCMFormat: ...
    def read(self, timeout: float = 0.25) -> AudioFrame | None: ...
    def stop(self) -> None: ...


class AudioPlayback(Protocol):
    def start(self, pcm: PCM, *, device: int | None = None) -> None: ...
    def wait(self) -> PlaybackResult: ...
    def stop(self) -> None: ...
