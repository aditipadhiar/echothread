import struct
from pathlib import Path
from unittest.mock import Mock

import pytest

from echothread.audio.wav import AudioMetadata, inspect_wav
from echothread.tts import SynthesisError, SynthesisRequest, SynthesisResult
from echothread.tts import kokoro


@pytest.fixture
def assets(tmp_path: Path) -> tuple[Path, Path]:
    model = tmp_path / "test.onnx"
    voices = tmp_path / "voices-v1.0.bin"
    model.touch()
    voices.touch()
    return model, voices


@pytest.mark.parametrize("text", ["", " \n\t"])
def test_blank_text(text: str) -> None:
    with pytest.raises(ValueError, match="Text must be a nonempty string"):
        SynthesisRequest(text, "af_heart")


@pytest.mark.parametrize("kwargs", [
    {"voice": ""}, {"language": " "}, {"speed": 0}, {"speed": -1}, {"speed": float("nan")},
    {"speed": float("inf")}, {"speed": True},
])
def test_invalid_request(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        SynthesisRequest(**({"text": "Hello", "voice": "af_heart"} | kwargs))


def test_lazy_initialization_and_inference(
    assets: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = Mock()
    engine.create.return_value = ([-1.0, 0.0, 1.0] * 8000, 24000)
    loader = Mock(return_value=engine)
    monkeypatch.setattr(kokoro, "perf_counter", iter([1.0, 1.25, 2.0, 2.125]).__next__)
    provider = kokoro.KokoroSynthesizer(assets[0], engine_factory=loader)
    loader.assert_not_called()

    request = SynthesisRequest(" Hello ", "af_heart", 1.25, "en-us")
    result = provider.synthesize(request)
    assert result.synthesis_seconds == 0.25
    assert result.audio_duration_seconds == 1.0
    assert result.real_time_factor == 0.25
    assert result.sample_rate == 24000
    assert result.channels == 1
    assert result.frame_count == 24000
    assert result.model == str(assets[0])
    assert result.voice == "af_heart"
    assert result.pcm16[:6] == struct.pack("<hhh", -32768, 0, 32767)
    loader.assert_called_once_with(*assets)
    engine.create.assert_called_once_with("Hello", voice="af_heart", speed=1.25, lang="en-us")

    assert provider.synthesize(request).synthesis_seconds == 0.125
    assert loader.call_count == 1


def test_write_wav(tmp_path: Path) -> None:
    result = SynthesisResult(b"\x01\x00" * 12000, 24000, "test", "af_heart", 0.1)
    path = tmp_path / "tts.wav"
    result.write_wav(path)
    assert inspect_wav(path) == AudioMetadata(0.5, 24000, 1)
    assert result.real_time_factor == 0.2
    with pytest.raises(FileExistsError):
        result.write_wav(path)


def test_invalid_speed_does_not_load_engine(assets: tuple[Path, Path]) -> None:
    loader = Mock()
    provider = kokoro.KokoroSynthesizer(*assets, engine_factory=loader)
    with pytest.raises(ValueError, match="between 0.5 and 2.0"):
        provider.synthesize(SynthesisRequest("Hello", "af_heart", speed=2.1))
    loader.assert_not_called()


@pytest.mark.parametrize("missing", [0, 1])
def test_missing_assets(assets: tuple[Path, Path], missing: int) -> None:
    assets[missing].unlink()
    loader = Mock()
    provider = kokoro.KokoroSynthesizer(*assets, engine_factory=loader)
    with pytest.raises(SynthesisError, match="is missing"):
        provider.synthesize(SynthesisRequest("Hello", "af_heart"))
    loader.assert_not_called()


@pytest.mark.parametrize(("error", "message"), [
    (ImportError("missing"), "Install the TTS extra"),
    (RuntimeError("bad model"), "Could not initialize Kokoro"),
])
def test_initialization_error(
    assets: tuple[Path, Path], error: Exception, message: str
) -> None:
    provider = kokoro.KokoroSynthesizer(*assets, engine_factory=Mock(side_effect=error))
    with pytest.raises(SynthesisError, match=message) as failure:
        provider.synthesize(SynthesisRequest("Hello", "af_heart"))
    assert failure.value.__cause__ is error


def test_inference_error(assets: tuple[Path, Path]) -> None:
    engine = Mock()
    engine.create.side_effect = ValueError("unknown voice")
    provider = kokoro.KokoroSynthesizer(*assets, engine_factory=Mock(return_value=engine))
    with pytest.raises(SynthesisError, match="unknown voice"):
        provider.synthesize(SynthesisRequest("Hello", "unknown"))


@pytest.mark.parametrize(("samples", "rate", "message"), [
    ([], 24000, "empty audio"),
    ([float("nan")], 24000, "non-finite"),
    ([float("inf")], 24000, "non-finite"),
    ([True], 24000, "invalid mono"),
    ([[0.1, 0.2]], 24000, "invalid mono"),
    ([0.0], 22050, "expected 24000 Hz"),
])
def test_bad_audio(
    assets: tuple[Path, Path], samples: list, rate: int, message: str
) -> None:
    engine = Mock()
    engine.create.return_value = samples, rate
    provider = kokoro.KokoroSynthesizer(*assets, engine_factory=Mock(return_value=engine))
    with pytest.raises(SynthesisError, match=message):
        provider.synthesize(SynthesisRequest("Hello", "af_heart"))
