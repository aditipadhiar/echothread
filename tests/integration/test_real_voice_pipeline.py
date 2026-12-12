"""Opt in with a local WAV and the existing Phase 1 model assets."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


def test_real_voice_pipeline(tmp_path: Path) -> None:
    wav = os.environ.get("ECHOTHREAD_TEST_VOICE_WAV")
    if not wav:
        pytest.skip("Set ECHOTHREAD_TEST_VOICE_WAV to opt in with a local speech WAV.")
    root = Path(__file__).resolve().parents[2]
    output = tmp_path / "reply.wav"
    report_path = tmp_path / "report.json"
    model = os.environ.get("ECHOTHREAD_TEST_VOICE_LLM", "llama3.2:latest")
    result = subprocess.run(
        [sys.executable, "scripts/run_voice_pipeline.py", str(Path(wav).resolve()), str(output),
         "--llm-model", model, "--report", str(report_path)],
        cwd=root, capture_output=True, text=True, timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(report_path.read_text())["result"]
    assert report["status"] == "success"
    assert report["transcription"]["text"].strip()
    assert report["response"]["text"].strip()
    assert output.is_file() and report["output_audio"]["duration_seconds"] > 0
