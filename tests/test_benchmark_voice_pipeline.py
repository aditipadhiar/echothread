import json
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from echothread.llm import ChatResponse, RuntimeMetrics
from echothread.stt import TranscriptionResult
from echothread.tts import SynthesisResult
from echothread.voice_pipeline import VoicePipeline


@pytest.fixture
def scripts(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import benchmark_voice_pipeline
    import run_voice_pipeline

    return benchmark_voice_pipeline, run_voice_pipeline


@pytest.fixture
def pipeline() -> VoicePipeline:
    stt = Mock()
    stt.transcribe.return_value = TranscriptionResult("Hello", "fake-stt", "en", 1, 0.1, 0.1)
    llm = Mock()
    llm.stream.return_value = ChatResponse(
        "fake-llm", "How can I help?", True, "stop", 1, 1.25, 1, 2, RuntimeMetrics(),
    )
    tts = Mock()
    tts.synthesize.return_value = SynthesisResult(b"\x01\x00" * 24000, 24000, "fake-tts", "voice", 0.5)
    return VoicePipeline(stt, llm, tts)


def test_benchmark_report_and_aggregation(
    scripts, pipeline: VoicePipeline, wav_file: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    benchmark, _ = scripts
    bad = wav_file.with_stem("missing")
    output = wav_file.parent / "results.json"
    output_dir = wav_file.parent / "audio"
    manifest = wav_file.parent / "references.json"
    manifest.write_text(json.dumps({wav_file.name: "hello!"}))
    build = Mock(return_value=(pipeline, {"ollama_server": "mock"}))
    monkeypatch.setattr(benchmark, "build_pipeline", build)
    monkeypatch.setattr(benchmark, "ffmpeg_version", lambda: None)
    monkeypatch.setattr(sys, "argv", [
        "benchmark_voice_pipeline.py", str(wav_file), str(bad), "--repeat", "2",
        "--wav-dir", str(output_dir), "--output", str(output), "--manifest", str(manifest),
    ])
    assert benchmark.main() == 1
    assert build.call_count == 1
    report = json.loads(output.read_text())
    assert report["unique_audio_samples"] == 2
    summary = report["summary"]
    assert summary["successful_attempts"] == summary["failed_attempts"] == 2
    assert summary["first_observed_total_latency"]["count"] == 1
    assert summary["subsequent_total_latency"]["count"] == 1
    assert summary["subsequent_stage_latencies"]["llm"]["count"] == 1
    first, failed = report["attempts"][:2]
    assert first["wer"] == first["cer"] == 0
    assert first["response_quality_manual_review"]
    assert first["result"]["output_wav_validated"]
    assert first["result"]["output_audio"]["sample_rate"] == 24000
    assert first["result"]["response"]["time_to_first_text_seconds"] == 0.25
    assert failed["result"]["failure"]["stage"] == "input_validation"
    assert len(list(output_dir.rglob("*.wav"))) == 2
    assert pipeline.recognizer.transcribe.call_count == 2


def test_single_run_report_and_exclusive_output(
    scripts, pipeline: VoicePipeline, wav_file: Path, monkeypatch: pytest.MonkeyPatch, capsys,
) -> None:
    _, cli = scripts
    output = wav_file.with_stem("output")
    report = wav_file.with_suffix(".json")
    monkeypatch.setattr(cli, "build_pipeline", lambda _: (pipeline, {}))
    monkeypatch.setattr(sys, "argv", ["run_voice_pipeline.py", str(wav_file), str(output), "--report", str(report)])
    assert cli.main() == 0
    saved = report.read_bytes()
    printed = capsys.readouterr().out
    assert "Status: success" in printed and "Transcript: Hello" in printed
    assert "Response: How can I help?" in printed
    assert json.loads(saved)["result"]["output_wav"] == str(output)
    with pytest.raises(SystemExit):
        cli.main()
    assert report.read_bytes() == saved
