import json
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from echothread.audio import PCM, AudioFrame, CaptureStats, PCMFormat
from echothread.audio.pcm import write_pcm_wav
from echothread.vad import Detection, VADDiscontinuityError


@pytest.fixture
def scripts(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import benchmark_vad
    import run_live_vad

    return benchmark_vad, run_live_vad


def test_benchmark_report(scripts, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    benchmark, _ = scripts
    wav = tmp_path / "input.wav"
    write_pcm_wav(wav, PCM(bytes(1280 * 2), PCMFormat(16000)))
    output = tmp_path / "report.json"
    detector = Mock()
    detector.detect.side_effect = lambda window: Detection(
        window.sequence, window.start_seconds, window.end_seconds, 0.75 if window.sequence else 0.25,
        bool(window.sequence), (window.sequence + 1) / 1000,
    )
    monkeypatch.setattr(benchmark, "SileroVAD", Mock(return_value=detector))
    monkeypatch.setattr(sys, "argv", [
        "benchmark_vad.py", str(wav), str(tmp_path / "missing.wav"), "--repeat", "2", "--output", str(output),
    ])
    assert benchmark.main() == 1
    report = json.loads(output.read_text())
    summary = report["summary"]
    assert summary["successful_attempts"] == summary["failed_attempts"] == 2
    assert summary["speech_windows"] == summary["non_speech_windows"] == 2
    assert summary["first_observed_inference_seconds"] == 0.001
    assert summary["subsequent_inference"]["p95_seconds"] == 0.002
    assert report["attempts"][0]["trailing_samples"] == 256
    assert report["attempts"][0]["real_time_factor"] >= 0
    assert report["attempts"][0]["detections"][1]["start_seconds"] == 0.032
    detector.prepare.assert_called_once()
    assert detector.reset.call_count == 4
    with pytest.raises(SystemExit):
        benchmark.main()


def test_live_stops_after_expected_samples(scripts, capsys) -> None:
    _, live = scripts
    capture = Mock(stats=CaptureStats(2, 0, 0))
    capture.start.return_value = PCMFormat(16000)
    pcm = PCM(bytes(640), PCMFormat(16000))
    capture.read.side_effect = [AudioFrame(0, 1., pcm), AudioFrame(1, 2., pcm)]
    detector = Mock()
    detector.detect.return_value = Detection(0, 0, 0.032, 0.6, True, 0.001)
    assert live.run_live(capture, detector, 0.04) == 0
    assert "trailing unclassified samples=128" in capsys.readouterr().out
    capture.stop.assert_called_once()


@pytest.mark.parametrize("fault", ["overflow", "gap", "interrupt"])
def test_live_cleanup_on_discontinuity_or_interrupt(scripts, fault: str) -> None:
    _, live = scripts
    capture = Mock(stats=CaptureStats(1, 0, fault == "overflow"))
    capture.start.return_value = PCMFormat(16000)
    capture.read.return_value = AudioFrame(2, 0., PCM(bytes(640), PCMFormat(16000)))
    if fault == "interrupt":
        capture.read.side_effect = KeyboardInterrupt
    detector = Mock()
    with pytest.raises(KeyboardInterrupt if fault == "interrupt" else VADDiscontinuityError):
        live.run_live(capture, detector, 0.1)
    capture.stop.assert_called_once()
    detector.detect.assert_not_called()
