import json
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from echothread.stt import TranscriptionError, TranscriptionResult

# CLI scripts are run from the source tree, outside the installed package.
@pytest.fixture
def benchmark(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import benchmark_stt
    return benchmark_stt


def test_aggregation(benchmark, wav_file: Path) -> None:
    recognizer = Mock()
    recognizer.transcribe.side_effect = [
        TranscriptionResult("cat", "local", "en", 1, 8, 8),
        TranscriptionError("failed"),
        TranscriptionResult("bat", "local", "en", 1, 2, 2),
        TranscriptionResult("cat", "local", "en", 1, 4, 4),
    ]
    attempts = benchmark.run_trials(recognizer, [wav_file], {wav_file: "cat"}, 4)
    assert attempts[0].wer == attempts[0].cer == 0
    assert attempts[1].error == "failed"
    assert attempts[2].wer == 1
    assert attempts[2].cer == 1 / 3
    assert benchmark.summarize(attempts) == {
        "successful_attempts": 3,
        "failed_attempts": 1,
        "first_call_latency": {
            "count": 1, "mean_seconds": 8, "median_seconds": 8, "p95_seconds": 8,
        },
        "subsequent_call_latency": {
            "count": 2, "mean_seconds": 3, "median_seconds": 3, "p95_seconds": 4,
        },
    }


def test_failed_first_call(benchmark, wav_file: Path) -> None:
    recognizer = Mock()
    recognizer.transcribe.side_effect = TranscriptionError("failed")
    attempts = benchmark.run_trials(recognizer, [wav_file], {}, 2)
    summary = benchmark.summarize(attempts)
    assert summary["failed_attempts"] == 2
    assert summary["first_call_latency"] == summary["subsequent_call_latency"] == {
        "count": 0, "mean_seconds": None, "median_seconds": None, "p95_seconds": None,
    }


def test_cli_export(benchmark, wav_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    manifest = wav_file.parent / "references.json"
    manifest.write_text(json.dumps({wav_file.name: "cat"}))
    output = wav_file.parent / "results" / "benchmark.json"
    recognizer = Mock()
    recognizer.transcribe.return_value = TranscriptionResult("cat", "local", "en", 1, 0.2, 0.2)
    monkeypatch.setattr(benchmark, "MLXWhisperRecognizer", Mock(return_value=recognizer))
    monkeypatch.setattr(benchmark, "ffmpeg_version", lambda: None)
    monkeypatch.setattr(sys, "argv", [
        "benchmark_stt.py", str(wav_file), "--manifest", str(manifest),
        "--repeat", "2", "--output", str(output),
    ])
    assert benchmark.main() == 0
    report = json.loads(output.read_text())
    assert report["configuration"]["repeat"] == 2
    assert report["summary"]["successful_attempts"] == 2
    assert report["attempts"][1]["result"]["real_time_factor"] == 0.2
