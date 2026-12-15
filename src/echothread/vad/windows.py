"""Accumulate consecutive PCM frames into sample-aligned inference windows."""

from echothread.audio import PCM, AudioFrame, PCMFormat
from echothread.vad import VADDiscontinuityError, VADInputError, VADWindow


class WindowAccumulator:
    def __init__(self, sample_rate: int, window_samples: int) -> None:
        self.format = PCMFormat(sample_rate)
        if type(window_samples) is not int or window_samples <= 0:
            raise ValueError("Window length must be a positive number of samples.")
        self.window_samples = window_samples
        self.reset()

    def reset(self) -> None:
        self._pending = bytearray()
        self._next_frame = 0
        self._next_window = 0
        self._closed = False

    def push(self, frame: AudioFrame) -> list[VADWindow]:
        if self._closed:
            raise VADDiscontinuityError("Accumulator is closed. Reset before adding audio.")
        if type(frame.sequence) is not int or frame.sequence != self._next_frame:
            self._closed = True
            raise VADDiscontinuityError(
                f"Expected frame {self._next_frame}, got {frame.sequence}. Audio continuity lost."
            )
        if frame.pcm.format != self.format:
            raise VADInputError(f"Expected {self.format.sample_rate} Hz mono signed 16-bit PCM.")
        self._next_frame += 1
        self._pending.extend(frame.pcm.data)
        size = self.window_samples * self.format.frame_bytes
        windows = []
        complete_bytes = len(self._pending) // size * size
        for offset in range(0, complete_bytes, size):
            sequence = self._next_window
            windows.append(VADWindow(
                sequence, sequence * self.window_samples,
                PCM(bytes(self._pending[offset:offset + size]), self.format),
            ))
            self._next_window += 1
        del self._pending[:complete_bytes]
        return windows

    def finish(self) -> int:
        """Close the stream and return the count of trailing samples left unclassified."""
        self._closed = True
        trailing = len(self._pending) // self.format.frame_bytes
        self._pending.clear()
        return trailing
