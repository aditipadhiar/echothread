"""Window-aligned endpoint detection for one continuous listening interval."""

from collections import deque
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

from echothread.audio import PCM, PCMFormat
from echothread.vad import Detection, VADDiscontinuityError, VADWindow
from echothread.vad.silero import SAMPLE_RATE, WINDOW_SAMPLES

WINDOW_MS = WINDOW_SAMPLES * 1000 // SAMPLE_RATE


@dataclass(frozen=True, slots=True)
class EndpointConfig:
    onset_ms: int = 96
    pre_roll_ms: int = 300
    min_speech_ms: int = 250
    silence_ms: int = 800
    max_utterance_ms: int = 30000
    initial_timeout_ms: int = 15000

    def __post_init__(self) -> None:
        for value in (self.onset_ms, self.min_speech_ms, self.silence_ms,
                      self.max_utterance_ms, self.initial_timeout_ms):
            if type(value) is not int or value <= 0:
                raise ValueError("Endpoint durations must be positive integer milliseconds.")
        if type(self.pre_roll_ms) is not int or self.pre_roll_ms < 0:
            raise ValueError("Pre-roll must be nonnegative integer milliseconds.")
        windows = self.effective_windows()
        if windows["maximum"] < max(windows["minimum"], windows["onset"]):
            raise ValueError("Maximum utterance must accommodate onset and minimum speech.")
        if windows["timeout"] < windows["onset"]:
            raise ValueError("Initial timeout must accommodate speech onset.")

    def effective_windows(self) -> dict[str, int]:
        durations = {
            "onset": self.onset_ms, "pre_roll": self.pre_roll_ms, "minimum": self.min_speech_ms,
            "silence": self.silence_ms, "timeout": self.initial_timeout_ms,
        }
        return {
            **{name: (value + WINDOW_MS - 1) // WINDOW_MS for name, value in durations.items()},
            "maximum": self.max_utterance_ms // WINDOW_MS,
        }


class EndpointState(StrEnum):
    WAITING = "waiting"
    ACTIVE = "speech active"
    TRAILING = "trailing silence"
    COMPLETE = "utterance complete"
    TIMED_OUT = "waiting timed out"
    DISCONTINUOUS = "discontinuous"


@dataclass(frozen=True, slots=True)
class Utterance:
    pcm: PCM
    start_seconds: float
    end_seconds: float
    reason: Literal["silence", "maximum"]
    confirmation_delay_seconds: float | None


class EndpointDetector:
    def __init__(self, config: EndpointConfig = EndpointConfig()) -> None:
        self._limits = config.effective_windows()
        self.reset()

    def reset(self) -> None:
        self.state = EndpointState.WAITING
        self._rolling: deque[VADWindow] = deque(
            maxlen=min(
                self._limits["pre_roll"] + self._limits["onset"],
                self._limits["maximum"] - max(0, self._limits["minimum"] - self._limits["onset"]),
            )
        )
        self._active: list[VADWindow] = []
        self._next = self._onset = self._speech = self._silence = 0

    def push(self, window: VADWindow, detection: Detection) -> Utterance | None:
        if self.state in (EndpointState.COMPLETE, EndpointState.TIMED_OUT, EndpointState.DISCONTINUOUS):
            raise VADDiscontinuityError("Endpoint stream has ended. Reset before adding windows.")
        if (
            window.sequence != self._next or window.start_sample != self._next * WINDOW_SAMPLES
            or window.pcm.format != PCMFormat(SAMPLE_RATE) or window.pcm.frame_count != WINDOW_SAMPLES
            or (detection.sequence, detection.start_seconds, detection.end_seconds)
            != (window.sequence, window.start_seconds, window.end_seconds)
        ):
            self.state = EndpointState.DISCONTINUOUS
            raise VADDiscontinuityError("Endpoint received a discontinuous or mismatched window.")
        self._next += 1
        if self.state == EndpointState.WAITING:
            self._rolling.append(window)
            self._onset = self._onset + 1 if detection.is_speech else 0
            if self._onset >= self._limits["onset"]:
                self._active = list(self._rolling)
                self._rolling.clear()
                self._speech = self._onset
                self.state = EndpointState.ACTIVE
            elif self._next >= self._limits["timeout"]:
                self.state = EndpointState.TIMED_OUT
        else:
            self._active.append(window)
            self._speech += detection.is_speech
            self._silence = 0 if detection.is_speech else self._silence + 1
            self.state = EndpointState.TRAILING if self._silence else EndpointState.ACTIVE
        if self.state not in (EndpointState.ACTIVE, EndpointState.TRAILING):
            return None
        maxed = len(self._active) >= self._limits["maximum"]
        ended = self._silence >= self._limits["silence"]
        if not (maxed or ended):
            return None
        if self._speech < self._limits["minimum"]:
            keep = min(self._silence, self._limits["pre_roll"])
            if keep:
                self._rolling.extend(self._active[-keep:])
            self._active.clear()
            self._onset = self._speech = self._silence = 0
            self.state = EndpointState.TIMED_OUT if self._next >= self._limits["timeout"] else EndpointState.WAITING
            return None
        first = self._active[0]
        pcm = PCM(b"".join(block.pcm.data for block in self._active), first.pcm.format)
        self._active.clear()
        self.state = EndpointState.COMPLETE
        return Utterance(
            pcm, first.start_seconds, window.end_seconds, "silence" if ended else "maximum",
            self._silence * WINDOW_SAMPLES / SAMPLE_RATE if ended else None,
        )
