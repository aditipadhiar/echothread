"""Explicitly enabled smoke tests for local audio hardware."""

import math
import os
import struct

import pytest

from echothread.audio import PCM, PCMFormat
from echothread.audio.sounddevice_backend import (
    SoundDeviceBackend, SoundDeviceCapture, SoundDevicePlayback,
)


def test_microphone_capture() -> None:
    if os.environ.get("ECHOTHREAD_TEST_MIC") != "1":
        pytest.skip("Set ECHOTHREAD_TEST_MIC=1 to activate the default microphone.")
    capture = SoundDeviceCapture()
    try:
        format = capture.start()
        frame = capture.read(timeout=3)
        assert frame is not None and frame.pcm.format == format
        assert frame.sequence == 0
    finally:
        capture.stop()
    assert capture.stats.device_overflows == 0


def test_speaker_playback() -> None:
    if os.environ.get("ECHOTHREAD_TEST_SPEAKER") != "1":
        pytest.skip("Set ECHOTHREAD_TEST_SPEAKER=1 to play a quiet tone.")
    backend = SoundDeviceBackend()
    device = backend.select("output")
    rate = backend.native_rate(device)
    data = b"".join(
        struct.pack("<h", round(500 * math.sin(2 * math.pi * 440 * i / rate)))
        for i in range(rate // 5)
    )
    playback = SoundDevicePlayback(backend)
    try:
        playback.start(PCM(data, PCMFormat(rate)), device=device.index)
        assert playback.wait().completed
    finally:
        playback.stop()
