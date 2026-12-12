#!/usr/bin/env python3
"""Synthesize local Kokoro samples, write WAVs, and summarize latency."""

import argparse
import json
import math
import os
import platform
import sys
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from statistics import mean, median
from tempfile import mkdtemp
from time import perf_counter

from echothread.tts import SpeechSynthesizer, SynthesisError, SynthesisRequest
from echothread.tts.kokoro import DEFAULT_MODEL, DEFAULT_VOICE, KokoroSynthesizer


@dataclass(slots=True)
class Attempt:
    sample: int
    repeat: int
    first_call: bool
    audio_duration_seconds: float | None = None
    sample_rate: int | None = None
    channels: int | None = None
    synthesis_seconds: float | None = None
    real_time_factor: float | None = None
    wav_write_seconds: float | None = None
    wav_path: str | None = None
    error: str | None = None


def run_trials(
    provider: SpeechSynthesizer, requests: list[SynthesisRequest], repeat: int, wav_dir: Path
) -> list[Attempt]:
    trials = []
    for index in range(1, repeat + 1):
        for sample, request in enumerate(requests, start=1):
            trial = Attempt(sample, index, not trials)
            trials.append(trial)
            try:
                result = provider.synthesize(request)
            except (SynthesisError, ValueError) as exc:
                trial.error = str(exc)
                continue
            trial.audio_duration_seconds = result.audio_duration_seconds
            trial.sample_rate = result.sample_rate
            trial.channels = result.channels
            trial.synthesis_seconds = result.synthesis_seconds
            trial.real_time_factor = result.real_time_factor
            target = wav_dir / f"sample-{sample:02d}-repeat-{index:02d}.wav"
            started = perf_counter()
            try:
                result.write_wav(target)
            except OSError as exc:
                trial.error = f"WAV write failed: {exc}"
                continue
            trial.wav_write_seconds = perf_counter() - started
            trial.wav_path = str(target)
    return trials


def summarize(trials: list[Attempt]) -> dict[str, int | float | None]:
    first = next((trial.synthesis_seconds for trial in trials if trial.first_call), None)
    warm = sorted(
        trial.synthesis_seconds for trial in trials
        if not trial.first_call and trial.synthesis_seconds is not None
    )
    failures = sum(trial.error is not None for trial in trials)
    return {
        "successful_attempts": len(trials) - failures,
        "failed_attempts": failures,
        "first_call_seconds": first,
        "subsequent_timing_count": len(warm),
        "subsequent_mean_seconds": mean(warm) if warm else None,
        "subsequent_median_seconds": median(warm) if warm else None,
        "subsequent_p95_seconds": warm[math.ceil(len(warm) * 0.95) - 1] if warm else None,
    }


def package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", nargs="+", help="Quote each text sample separately")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Local ONNX model file")
    parser.add_argument("--voices", type=Path, help="Local voice pack, defaults to alongside the model")
    parser.add_argument("--voice", default=DEFAULT_VOICE)
    parser.add_argument("--language", default="en-us")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--wav-dir", type=Path, default=Path("artifacts/tts"), help="WAV run parent")
    parser.add_argument("--output", type=Path, help="Optional new JSON report file")
    args = parser.parse_args()

    if args.repeat < 1:
        parser.error("--repeat must be at least 1")
    try:
        requests = [
            SynthesisRequest(text, args.voice, args.speed, args.language) for text in args.text
        ]
    except ValueError as exc:
        parser.error(str(exc))
    if not 0.5 <= args.speed <= 2.0:
        parser.error("--speed must be between 0.5 and 2.0 for Kokoro")
    if args.output and (args.output.exists() or args.output.is_symlink()):
        parser.error("--output must name a new file")

    provider = KokoroSynthesizer(args.model, args.voices)
    started = datetime.now(UTC).isoformat()
    try:
        args.wav_dir.mkdir(parents=True, exist_ok=True)
        run_dir = Path(mkdtemp(prefix="run-", dir=args.wav_dir))
    except OSError as exc:
        parser.error(f"Could not create a WAV run directory: {exc}")

    trials = run_trials(provider, requests, args.repeat, run_dir)
    summary = summarize(trials)
    report = {
        "schema_version": 1,
        "started_at": started,
        "environment": {
            "system": platform.system(),
            "os_version": platform.mac_ver()[0] or platform.release(),
            "architecture": platform.machine(),
            "python": platform.python_version(),
            "kokoro_onnx": package_version("kokoro-onnx"),
            "onnxruntime": package_version("onnxruntime"),
            "onnx_provider_override": os.environ.get("ONNX_PROVIDER"),
        },
        "configuration": {
            "model_path": str(provider.model_path),
            "voices_path": str(provider.voices_path),
            "voice": args.voice,
            "language": args.language,
            "speed": args.speed,
            "repeat": args.repeat,
            "samples": args.text,
            "wav_dir": str(run_dir),
        },
        "timing": {
            "synthesis": "Local backend initialization when needed, phonemization and inference.",
            "wav_write": "Opening, writing and closing the WAV after PCM conversion.",
            "downloads_included": False,
            "p95_method": "nearest rank",
        },
        "summary": summary,
        "attempts": [asdict(trial) for trial in trials],
    }
    payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    try:
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as output:
                output.write(payload)
            print(f"Report: {args.output}")
        else:
            print(payload, end="")
    except OSError as exc:
        print(f"Could not write benchmark report: {exc}", file=sys.stderr)
        return 2
    return int(bool(summary["failed_attempts"]))


if __name__ == "__main__":
    raise SystemExit(main())
