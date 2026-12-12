import json
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from echothread.tts import SynthesisError, SynthesisRequest, SynthesisResult


@pytest.fixture
def benchmark(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import benchmark_tts

    return benchmark_tts


def test_cli_report_and_wav_output(
    benchmark, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "reports" / "run.json"
    model = tmp_path / "model.onnx"
    voices = tmp_path / "style.bin"
    provider = Mock(model_path=model, voices_path=voices)
    provider.synthesize.side_effect = [
        SynthesisResult(b"\x01\x00" * 24000, 24000, "model", "af_heart", 2),
        SynthesisError("voice unavailable"),
        SynthesisResult(b"\x01\x00" * 24000, 24000, "model", "af_heart", 0.5),
        SynthesisResult(b"\x01\x00" * 24000, 24000, "model", "af_heart", 0.25),
    ]
    factory = Mock(return_value=provider)
    monkeypatch.setattr(benchmark, "KokoroSynthesizer", factory)
    monkeypatch.setattr(sys, "argv", [
        "benchmark_tts.py", "One utterance", "Two utterances", "--repeat", "2",
        "--model", str(model), "--voices", str(voices), "--speed", "1.2",
        "--wav-dir", str(tmp_path / "wavs"), "--output", str(output),
    ])

    assert benchmark.main() == 1
    factory.assert_called_once_with(model, voices)
    assert provider.synthesize.call_args_list[0].args[0].speed == 1.2
    report = json.loads(output.read_text())
    assert report["configuration"]["samples"] == ["One utterance", "Two utterances"]
    assert report["timing"]["downloads_included"] is False
    assert report["summary"] == {
        "successful_attempts": 3, "failed_attempts": 1, "first_call_seconds": 2,
        "subsequent_timing_count": 2, "subsequent_mean_seconds": 0.375,
        "subsequent_median_seconds": 0.375, "subsequent_p95_seconds": 0.5,
    }
    assert report["attempts"][0]["real_time_factor"] == 2
    assert report["attempts"][0]["wav_write_seconds"] >= 0
    assert Path(report["attempts"][0]["wav_path"]).is_file()
    assert report["attempts"][1]["synthesis_seconds"] is None
    assert report["attempts"][1]["wav_path"] is None
    assert len(list((tmp_path / "wavs").rglob("*.wav"))) == 3


def test_file_failure_preserves_synthesis_timing(benchmark, tmp_path: Path) -> None:
    target = tmp_path / "sample-01-repeat-01.wav"
    target.write_bytes(b"existing")
    provider = Mock()
    provider.synthesize.return_value = SynthesisResult(b"\x01\x00", 24000, "model", "voice", 0.5)
    attempts = benchmark.run_trials(provider, [SynthesisRequest("Hello", "voice")], 1, tmp_path)
    assert attempts[0].error.startswith("WAV write failed")
    assert benchmark.summarize(attempts)["first_call_seconds"] == 0.5
    assert benchmark.summarize(attempts)["failed_attempts"] == 1
    assert target.read_bytes() == b"existing"
