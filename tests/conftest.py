import wave
from pathlib import Path

import pytest


@pytest.fixture
def wav_file(tmp_path: Path) -> Path:
    path = tmp_path / "speech.wav"
    with wave.open(str(path), "wb") as recording:
        recording.setparams((2, 2, 8000, 0, "NONE", "not compressed"))
        recording.writeframes(bytes(8000 * 2 * 2))
    return path
