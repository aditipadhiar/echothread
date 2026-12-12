"""Explicitly opt in with an already downloaded local model and voice pack."""

import os
from pathlib import Path

import pytest

from echothread.audio.wav import inspect_wav
from echothread.tts import SynthesisRequest
from echothread.tts.kokoro import DEFAULT_VOICE, KokoroSynthesizer


def test_local_kokoro(tmp_path: Path) -> None:
    model = os.environ.get("ECHOTHREAD_TEST_KOKORO_MODEL")
    if not model:
        pytest.skip("Set ECHOTHREAD_TEST_KOKORO_MODEL to opt in.")
    voices = os.environ.get("ECHOTHREAD_TEST_KOKORO_VOICES")
    provider = KokoroSynthesizer(Path(model), Path(voices) if voices else None)
    result = provider.synthesize(SynthesisRequest("EchoThread can speak.", DEFAULT_VOICE))
    target = tmp_path / "speech.wav"
    result.write_wav(target)
    info = inspect_wav(target)
    assert info.sample_rate == 24000
    assert info.channels == 1
    assert info.duration_seconds > 0
    assert any(result.pcm16)
