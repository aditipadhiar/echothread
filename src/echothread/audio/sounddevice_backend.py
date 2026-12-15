"""Sounddevice raw-stream adapters, loaded only when audio devices are queried."""

import math
from collections.abc import Callable
from queue import Empty, Full, Queue
from threading import Event
from time import monotonic
from types import ModuleType

from echothread.audio import (
    AudioDevice, AudioDeviceError, AudioFrame, AudioStreamError, CaptureConfig,
    CaptureStats, Direction, PCM, PCMFormat, PlaybackResult,
)


class SoundDeviceBackend:
    def __init__(self, module: ModuleType | None = None) -> None:
        self._module = module

    @property
    def module(self) -> ModuleType:
        if self._module is None:
            try:
                import sounddevice
            except (ImportError, OSError) as exc:
                raise AudioDeviceError(
                    "Could not load sounddevice/PortAudio. Install EchoThread's audio extra."
                ) from exc
            self._module = sounddevice
        return self._module

    def devices(self) -> list[AudioDevice]:
        try:
            module = self.module
            input_default, output_default = module.default.device
            apis = module.query_hostapis()
            return [
                AudioDevice(
                    index, info["name"], apis[info["hostapi"]]["name"],
                    info["max_input_channels"], info["max_output_channels"],
                    info["default_samplerate"], index == input_default, index == output_default,
                )
                for index, info in enumerate(module.query_devices())
            ]
        except AudioDeviceError:
            raise
        except Exception as exc:
            raise AudioDeviceError(f"Could not enumerate audio devices: {exc}") from exc

    def select(self, direction: Direction, index: int | None = None) -> AudioDevice:
        if index is not None and (type(index) is not int or index < 0):
            raise AudioDeviceError("Device index must be a nonnegative integer.")
        for device in self.devices():
            default = device.default_input if direction == "input" else device.default_output
            if (index is None and default) or index == device.index:
                channels = device.input_channels if direction == "input" else device.output_channels
                if channels:
                    return device
                break
        label = "default" if index is None else str(index)
        raise AudioDeviceError(f"No usable {direction} device at {label}. Run scripts/audio_devices.py.")

    def native_rate(self, device: AudioDevice) -> int:
        rate = device.default_sample_rate
        if not math.isfinite(rate) or rate <= 0 or rate != int(rate):
            raise AudioDeviceError(f"Device {device.index} has no usable integer default sample rate.")
        return int(rate)

    def check(self, direction: Direction, device: AudioDevice, format: PCMFormat) -> None:
        maximum = device.input_channels if direction == "input" else device.output_channels
        if format.channels > maximum:
            raise AudioDeviceError(
                f"{direction.capitalize()} device {device.index} supports at most {maximum} channels."
            )
        try:
            module = self.module
            check = module.check_input_settings if direction == "input" else module.check_output_settings
            check(device=device.index, channels=format.channels, dtype="int16", samplerate=format.sample_rate)
        except Exception as exc:
            raise AudioDeviceError(
                f"{direction.capitalize()} device {device.index} rejected {format.sample_rate} Hz "
                f"with {format.channels} channel(s). Device default is {device.default_sample_rate:g} Hz. {exc}"
            ) from exc


def _stop_and_close(stream, *, abort: bool) -> None:
    try:
        try:
            stream.abort() if abort else stream.stop()
        finally:
            stream.close()
    except Exception as exc:
        raise AudioStreamError(f"Could not stop or close the audio stream: {exc}") from exc


class SoundDeviceCapture:
    def __init__(
        self,
        config: CaptureConfig = CaptureConfig(),
        backend: SoundDeviceBackend | None = None,
        *,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        self.config = config
        self.backend = backend if backend is not None else SoundDeviceBackend()
        self._clock = clock
        self._queue: Queue[AudioFrame] = Queue(maxsize=config.buffer_frames)
        self._stream = None
        self._received = self._dropped = self._overflows = 0
        self._callback_error: str | None = None

    @property
    def stats(self) -> CaptureStats:
        return CaptureStats(self._received, self._dropped, self._overflows)

    def start(self) -> PCMFormat:
        if self._stream is not None:
            raise AudioStreamError("Capture is already running.")
        device = self.backend.select("input", self.config.device)
        format = PCMFormat(self.config.sample_rate or self.backend.native_rate(device))
        block_size = self.config.block_size(format)
        self.backend.check("input", device, format)
        self._queue = Queue(maxsize=self.config.buffer_frames)
        self._received = self._dropped = self._overflows = 0
        self._callback_error = None
        module = self.backend.module

        def callback(indata, frames, _time, status):
            received = self._clock()
            sequence = self._received
            self._received += 1
            self._overflows += bool(status.input_overflow)
            if frames <= 0 or len(indata) != frames * format.frame_bytes:
                self._callback_error = "Microphone returned an invalid PCM block."
                raise module.CallbackAbort
            try:
                self._queue.put_nowait(AudioFrame(sequence, received, PCM(bytes(indata), format)))
            except Full:
                self._dropped += 1

        try:
            self._stream = module.RawInputStream(
                device=device.index, channels=1, dtype="int16", samplerate=format.sample_rate,
                blocksize=block_size, callback=callback,
            )
            self._stream.start()
        except (Exception, KeyboardInterrupt) as exc:
            self.stop()
            if isinstance(exc, KeyboardInterrupt):
                raise
            raise AudioStreamError(
                f"Could not start microphone capture: {exc}. Check macOS microphone permissions."
            ) from exc
        return format

    def read(self, timeout: float = 0.25) -> AudioFrame | None:
        try:
            return self._queue.get(timeout=timeout)
        except Empty:
            if self._callback_error is not None:
                raise AudioStreamError(self._callback_error)
            if self._stream is not None:
                try:
                    active = self._stream.active
                except Exception as exc:
                    raise AudioStreamError(f"Could not query microphone stream: {exc}") from exc
                if not active:
                    raise AudioStreamError("Microphone stream stopped unexpectedly.")
            return None

    def stop(self) -> None:
        stream, self._stream = self._stream, None
        if stream is not None:
            _stop_and_close(stream, abort=False)


class SoundDevicePlayback:
    def __init__(self, backend: SoundDeviceBackend | None = None) -> None:
        self.backend = backend if backend is not None else SoundDeviceBackend()
        self._stream = None
        self._finished = Event()
        self._submitted = False
        self._cancelled = False
        self._underflows = 0
        self._deadline: float | None = None

    def start(self, pcm: PCM, *, device: int | None = None) -> None:
        if self._stream is not None:
            raise AudioStreamError("Close the current playback stream before starting another.")
        selected = self.backend.select("output", device)
        self.backend.check("output", selected, pcm.format)
        module = self.backend.module
        self._finished.clear()
        self._submitted = self._cancelled = False
        self._underflows = 0
        self._deadline = None
        offset = 0

        def callback(outdata, frames, _time, status):
            nonlocal offset
            self._underflows += bool(status.output_underflow)
            size = frames * pcm.format.frame_bytes
            chunk = pcm.data[offset:offset + size]
            offset += len(chunk)
            outdata[:] = chunk if len(chunk) == size else chunk.ljust(size, b"\0")
            if offset == len(pcm.data):
                self._submitted = True
                raise module.CallbackStop

        try:
            self._stream = module.RawOutputStream(
                device=selected.index, channels=pcm.format.channels, dtype="int16",
                samplerate=pcm.format.sample_rate, callback=callback,
                finished_callback=self._finished.set,
            )
            self._stream.start()
            self._deadline = monotonic() + pcm.duration_seconds + 5
        except (Exception, KeyboardInterrupt) as exc:
            self.stop()
            if isinstance(exc, KeyboardInterrupt):
                raise
            raise AudioStreamError(f"Could not start speaker playback: {exc}") from exc

    def wait(self) -> PlaybackResult:
        if self._deadline is None:
            raise AudioStreamError("Playback has not started.")
        while not self._finished.wait(timeout=0.1):
            if monotonic() >= self._deadline:
                raise AudioStreamError("Playback did not complete before the timeout.")
        if not (self._submitted or self._cancelled):
            raise AudioStreamError("Playback stopped before submitting all audio.")
        return PlaybackResult(self._submitted and not self._cancelled, self._underflows)

    def stop(self) -> None:
        stream, self._stream = self._stream, None
        if stream is not None:
            finished = self._finished.is_set()
            self._cancelled = not finished
            try:
                _stop_and_close(stream, abort=not finished)
            finally:
                self._finished.set()
