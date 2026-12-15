import struct
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from echothread.audio import (
    AudioDeviceError, AudioStreamError, CaptureConfig, PCM, PCMFormat, PlaybackResult,
)
from echothread.audio.pcm import read_pcm_wav, resample_pcm, write_pcm_wav
from echothread.audio.sounddevice_backend import (
    SoundDeviceBackend, SoundDeviceCapture, SoundDevicePlayback,
)
from echothread.audio.wav import AudioMetadata, AudioValidationError


class CallbackStop(Exception):
    pass


@pytest.fixture
def module() -> Mock:
    mock = Mock()
    mock.default.device = (0, 1)
    mock.query_hostapis.return_value = [{"name": "Core Audio"}]
    mock.query_devices.return_value = [
        {"name": "Microphone", "hostapi": 0, "max_input_channels": 1,
         "max_output_channels": 0, "default_samplerate": 48000.0},
        {"name": "Speakers", "hostapi": 0, "max_input_channels": 0,
         "max_output_channels": 2, "default_samplerate": 44100.0},
    ]
    mock.CallbackStop = CallbackStop
    return mock


@pytest.mark.parametrize("options", [
    {"sample_rate": 0}, {"frame_ms": 0}, {"sample_rate": 44100, "frame_ms": 1},
    {"buffer_frames": 0}, {"device": -1},
])
def test_invalid_config(options: dict) -> None:
    with pytest.raises(ValueError):
        CaptureConfig(**options)


def test_default_devices_and_explicit_selection(module: Mock) -> None:
    backend = SoundDeviceBackend(module)
    module.query_devices.assert_not_called()
    assert backend.select("input").name == "Microphone"
    speaker = backend.select("output", 1)
    assert speaker.default_output and speaker.host_api == "Core Audio"
    assert backend.native_rate(speaker) == 44100
    with pytest.raises(AudioDeviceError, match="No usable input device"):
        backend.select("input", 1)
    module.default.device = (-1, 1)
    with pytest.raises(AudioDeviceError, match="No usable input device"):
        backend.select("input")


def test_format_capability(module: Mock) -> None:
    backend = SoundDeviceBackend(module)
    module.check_input_settings.side_effect = ValueError("unsupported")
    with pytest.raises(AudioDeviceError, match="16000 Hz"):
        SoundDeviceCapture(CaptureConfig(sample_rate=16000), backend).start()
    module.RawInputStream.assert_not_called()
    with pytest.raises(AudioDeviceError, match="at most 1 channels"):
        backend.check("input", backend.select("input"), PCMFormat(48000, 2))
    module.check_output_settings.side_effect = ValueError("unsupported")
    with pytest.raises(AudioDeviceError, match="24000 Hz"):
        SoundDevicePlayback(backend).start(PCM(b"\0\0", PCMFormat(24000)))
    module.RawOutputStream.assert_not_called()


def test_capture_order_timing_and_overflow(module: Mock) -> None:
    capture = SoundDeviceCapture(
        CaptureConfig(buffer_frames=2), SoundDeviceBackend(module), clock=iter([1., 2., 3., 4.]).__next__,
    )
    assert capture.start() == PCMFormat(48000)
    options = module.RawInputStream.call_args.kwargs
    assert options["blocksize"] == 960
    callback = options["callback"]
    with pytest.raises(AudioStreamError, match="already running"):
        capture.start()
    for index in range(3):
        callback(bytes(1920), 960, None, SimpleNamespace(input_overflow=index == 2))
    first = capture.read(timeout=0)
    assert (first.sequence, first.received_monotonic, first.pcm.duration_seconds) == (0, 1., 0.02)
    callback(bytes(1920), 960, None, SimpleNamespace(input_overflow=False))
    assert [capture.read(timeout=0).sequence for _ in range(2)] == [1, 3]
    assert capture.read(timeout=0) is None
    assert capture.stats.received_blocks == 4
    assert capture.stats.dropped_blocks == capture.stats.device_overflows == 1
    capture.stop()
    capture.stop()
    module.RawInputStream.return_value.stop.assert_called_once()
    module.RawInputStream.return_value.close.assert_called_once()


def test_capture_closes_after_start_failure(module: Mock) -> None:
    module.RawInputStream.return_value.start.side_effect = OSError("disconnected")
    capture = SoundDeviceCapture(backend=SoundDeviceBackend(module))
    with pytest.raises(AudioStreamError, match="disconnected"):
        capture.start()
    module.RawInputStream.return_value.close.assert_called_once()


def test_capture_closes_even_when_stop_fails(module: Mock) -> None:
    capture = SoundDeviceCapture(backend=SoundDeviceBackend(module))
    capture.start()
    module.RawInputStream.return_value.stop.side_effect = OSError("device vanished")
    with pytest.raises(AudioStreamError, match="device vanished"):
        capture.stop()
    module.RawInputStream.return_value.close.assert_called_once()


def test_playback_completion_padding_and_underflow(module: Mock) -> None:
    playback = SoundDevicePlayback(SoundDeviceBackend(module))
    playback.start(PCM(b"\x01\0\x02\0\x03\0", PCMFormat(24000)))
    options = module.RawOutputStream.call_args.kwargs
    block = bytearray(4)
    callback = options["callback"]
    callback(block, 2, None, SimpleNamespace(output_underflow=False))
    assert block == b"\x01\0\x02\0"
    with pytest.raises(CallbackStop):
        callback(block, 2, None, SimpleNamespace(output_underflow=True))
    assert block == b"\x03\0\0\0"
    options["finished_callback"]()
    assert playback.wait() == PlaybackResult(True, 1)
    playback.stop()
    module.RawOutputStream.return_value.stop.assert_called_once()
    module.RawOutputStream.return_value.close.assert_called_once()


def test_playback_cancellation_and_unexpected_finish(module: Mock) -> None:
    playback = SoundDevicePlayback(SoundDeviceBackend(module))
    pcm = PCM(bytes(4), PCMFormat(24000))
    playback.start(pcm)
    playback.stop()
    assert playback.wait() == PlaybackResult(False, 0)
    module.RawOutputStream.return_value.abort.assert_called_once()
    module.RawOutputStream.return_value.close.assert_called_once()
    playback.start(pcm)
    module.RawOutputStream.call_args.kwargs["finished_callback"]()
    with pytest.raises(AudioStreamError, match="before submitting"):
        playback.wait()
    playback.stop()


def test_wav_round_trip_and_no_overwrite(tmp_path: Path) -> None:
    pcm = PCM(bytes(16000 * 2), PCMFormat(16000))
    path = tmp_path / "capture.wav"
    assert write_pcm_wav(path, pcm) == AudioMetadata(1.0, 16000, 1)
    assert read_pcm_wav(path) == pcm
    with pytest.raises(FileExistsError):
        write_pcm_wav(path, PCM(b"\x01\0", PCMFormat(16000)))
    assert read_pcm_wav(path) == pcm
    with pytest.raises(AudioValidationError):
        read_pcm_wav(path.with_suffix(".mp3"))


def test_rate_conversion_and_native_noop() -> None:
    pcm = PCM(struct.pack("<hh", 1000, -1000) * 4800, PCMFormat(48000, 2))
    assert resample_pcm(pcm, 48000) is pcm
    pytest.importorskip("scipy")
    converted = resample_pcm(pcm, 16000)
    assert converted.format == PCMFormat(16000, 2)
    assert converted.frame_count == 1600 and converted.duration_seconds == pcm.duration_seconds
    left, right = struct.unpack_from("<hh", converted.data, 800 * 4)
    assert left == -right and left > 990
    with pytest.raises(ValueError):
        resample_pcm(pcm, 0)


def test_invalid_capture_block_is_reported(module: Mock) -> None:
    module.CallbackAbort = type("CallbackAbort", (Exception,), {})
    capture = SoundDeviceCapture(backend=SoundDeviceBackend(module))
    capture.start()
    callback = module.RawInputStream.call_args.kwargs["callback"]
    with pytest.raises(module.CallbackAbort):
        callback(b"\0", 1, None, SimpleNamespace(input_overflow=False))
    with pytest.raises(AudioStreamError, match="invalid PCM block"):
        capture.read(timeout=0)
    capture.stop()
