"""Opt-in real Silero test with a local model and synthetic PCM."""

import os
from pathlib import Path

import pytest

from echothread.audio import PCM, PCMFormat
from echothread.vad import VADWindow
from echothread.vad.silero import SAMPLE_RATE, WINDOW_SAMPLES, SileroVAD


def test_real_silero_vad() -> None:
    model = os.environ.get("ECHOTHREAD_TEST_VAD_MODEL")
    if not model:
        pytest.skip("Set ECHOTHREAD_TEST_VAD_MODEL to an existing Silero v6.2 ONNX file.")
    detector = SileroVAD(Path(model))
    pcm = PCM(bytes(WINDOW_SAMPLES * 2), PCMFormat(SAMPLE_RATE))
    first = detector.detect(VADWindow(0, 0, pcm))
    assert 0 <= first.probability <= 1
    second = detector.detect(VADWindow(1, WINDOW_SAMPLES, pcm))
    assert second.start_seconds == first.end_seconds
    detector.reset()
    assert detector.detect(VADWindow(0, 0, pcm)).probability == pytest.approx(first.probability)
