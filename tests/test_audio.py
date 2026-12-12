import struct
import wave
from pathlib import Path

import pytest

from echothread.audio.wav import AudioMetadata, AudioValidationError, inspect_wav


def test_wav_metadata(wav_file: Path) -> None:
    assert inspect_wav(wav_file) == AudioMetadata(1.0, 8000, 2)


@pytest.mark.parametrize(("data", "message"), [
    (b"", "file is empty"),
    (b"invalid", "valid uncompressed PCM WAV"),
])
def test_bad_wav(tmp_path: Path, data: bytes, message: str) -> None:
    path = tmp_path / "recording.wav"
    path.write_bytes(data)
    with pytest.raises(AudioValidationError, match=message):
        inspect_wav(path)


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(AudioValidationError, match="file is missing"):
        inspect_wav(tmp_path / "missing.wav")


def test_non_file(tmp_path: Path) -> None:
    with pytest.raises(AudioValidationError, match="regular local WAV"):
        inspect_wav(tmp_path)


def test_unsupported_extension(wav_file: Path) -> None:
    renamed = wav_file.rename(wav_file.with_suffix(".mp3"))
    with pytest.raises(AudioValidationError, match="unsupported extension"):
        inspect_wav(renamed)


def test_zero_duration(wav_file: Path) -> None:
    with wave.open(str(wav_file), "wb") as recording:
        recording.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
    with pytest.raises(AudioValidationError, match="no complete audio frames"):
        inspect_wav(wav_file)


@pytest.mark.parametrize(("offset", "value", "message"), [
    (24, struct.pack("<I", 0), "invalid sample rate"),
    (20, struct.pack("<H", 3), "valid uncompressed PCM WAV"),
    (40, struct.pack("<I", 31999), "incomplete PCM frame"),
])
def test_invalid_wav_fields(wav_file: Path, offset: int, value: bytes, message: str) -> None:
    with wav_file.open("r+b") as recording:
        recording.seek(offset)
        recording.write(value)
    with pytest.raises(AudioValidationError, match=message):
        inspect_wav(wav_file)


def test_truncated_wav(wav_file: Path) -> None:
    wav_file.write_bytes(wav_file.read_bytes()[:-1])
    with pytest.raises(AudioValidationError, match="truncated PCM data"):
        inspect_wav(wav_file)
