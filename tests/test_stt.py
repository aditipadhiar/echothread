import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from echothread.audio.wav import AudioValidationError
from echothread.stt import TranscriptionError, TranscriptionResult
from echothread.stt import mlx_whisper as provider


@pytest.fixture
def whisper(monkeypatch: pytest.MonkeyPatch) -> Mock:
    transcribe = Mock()
    monkeypatch.setattr(provider.shutil, "which", lambda _: "/ffmpeg")
    monkeypatch.setitem(sys.modules, "mlx_whisper", SimpleNamespace(transcribe=transcribe))
    return transcribe


@pytest.mark.parametrize("language", ["en", None])
def test_transcription(
    wav_file: Path, monkeypatch: pytest.MonkeyPatch, whisper: Mock, language: str | None
) -> None:
    options = {"language": language} if language is not None else {}
    whisper.return_value = {"text": "  Do the thing. ", **options}
    monkeypatch.setattr(provider, "perf_counter", iter([10.0, 10.5]).__next__)
    recognizer = provider.MLXWhisperRecognizer(model="models/custom")
    whisper.assert_not_called()
    assert recognizer.transcribe(wav_file) == TranscriptionResult(
        "Do the thing.", "models/custom", language, 1.0, 0.5, 0.5,
    )
    whisper.assert_called_once_with(
        str(wav_file.resolve()), path_or_hf_repo="models/custom", language="en",
        task="transcribe", temperature=0.0, verbose=None,
    )


def test_missing_audio(tmp_path: Path, whisper: Mock) -> None:
    with pytest.raises(AudioValidationError, match="file is missing"):
        provider.MLXWhisperRecognizer().transcribe(tmp_path / "missing.wav")
    whisper.assert_not_called()


def test_missing_ffmpeg(wav_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(provider.shutil, "which", lambda _: None)
    with pytest.raises(TranscriptionError, match="brew install ffmpeg"):
        provider.MLXWhisperRecognizer().transcribe(wav_file)


def test_missing_optional_package(wav_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(provider.shutil, "which", lambda _: "/ffmpeg")
    monkeypatch.setitem(sys.modules, "mlx_whisper", None)
    with pytest.raises(TranscriptionError, match="Install the stt extra"):
        provider.MLXWhisperRecognizer().transcribe(wav_file)


def test_provider_failure(wav_file: Path, whisper: Mock) -> None:
    whisper.side_effect = RuntimeError("model cannot load")
    with pytest.raises(TranscriptionError, match="model cannot load") as error:
        provider.MLXWhisperRecognizer().transcribe(wav_file)
    assert error.value.__cause__ is whisper.side_effect
