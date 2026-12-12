"""Opt-in smoke test with a pre-downloaded model and a local speech recording."""

import os
from pathlib import Path

import pytest

from echothread.stt.mlx_whisper import MLXWhisperRecognizer


def test_local_model() -> None:
    model = os.environ.get("ECHOTHREAD_TEST_MODEL")
    wav = os.environ.get("ECHOTHREAD_TEST_WAV")
    if not model or not wav:
        pytest.skip("Set ECHOTHREAD_TEST_MODEL and ECHOTHREAD_TEST_WAV to opt in.")
    model_path = Path(model).resolve()
    assert (model_path / "config.json").is_file(), "Provide a downloaded local MLX model directory."
    result = MLXWhisperRecognizer(model=str(model_path)).transcribe(Path(wav))
    assert result.text
    assert result.processing_seconds > 0
    assert result.audio_duration_seconds > 0
