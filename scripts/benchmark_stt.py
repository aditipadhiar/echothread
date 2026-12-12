#!/usr/bin/env python3
"""Transcribe local WAV files and report repeatable benchmark results as JSON."""

import argparse
import json
import math
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from statistics import mean, median

from echothread.audio.wav import AudioValidationError
from echothread.evaluation.metrics import character_error_rate, word_error_rate
from echothread.stt import SpeechRecognizer, TranscriptionError, TranscriptionResult
from echothread.stt.mlx_whisper import DEFAULT_LANGUAGE, DEFAULT_MODEL, MLXWhisperRecognizer


@dataclass(frozen=True, slots=True)
class Attempt:
    path: str
    repeat: int
    first_call: bool
    reference: str | None
    result: TranscriptionResult | None = None
    error: str | None = None
    wer: float | None = None
    cer: float | None = None


def load_references(manifest: Path) -> dict[Path, str]:
    data = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not all(isinstance(value, str) for value in data.values()):
        raise ValueError("Manifest must be a JSON object mapping WAV paths to transcript strings.")
    references: dict[Path, str] = {}
    for filename, transcript in data.items():
        path = (manifest.parent / filename).resolve()
        if path in references:
            raise ValueError(f"Duplicate manifest path: {path}")
        references[path] = transcript
    return references


def run_trials(
    recognizer: SpeechRecognizer,
    paths: list[Path],
    references: dict[Path, str],
    repeats: int,
) -> list[Attempt]:
    attempts: list[Attempt] = []
    for repeat in range(1, repeats + 1):
        for path in paths:
            reference = references.get(path)
            first_call = not attempts
            try:
                result = recognizer.transcribe(path)
            except (AudioValidationError, TranscriptionError) as exc:
                attempts.append(Attempt(str(path), repeat, first_call, reference, error=str(exc)))
                continue
            attempts.append(Attempt(
                str(path), repeat, first_call, reference, result=result,
                wer=word_error_rate(reference, result.text) if reference is not None else None,
                cer=character_error_rate(reference, result.text) if reference is not None else None,
            ))
    return attempts


def latency_stats(seconds: list[float]) -> dict[str, int | float | None]:
    ordered = sorted(seconds)
    return {
        "count": len(ordered),
        "mean_seconds": mean(ordered) if ordered else None,
        "median_seconds": median(ordered) if ordered else None,
        "p95_seconds": ordered[math.ceil(0.95 * len(ordered)) - 1] if ordered else None,
    }


def summarize(attempts: list[Attempt]) -> dict:
    first: list[float] = []
    subsequent: list[float] = []
    for attempt in attempts:
        if attempt.result is not None:
            timings = first if attempt.first_call else subsequent
            timings.append(attempt.result.processing_seconds)
    successful = len(first) + len(subsequent)
    return {
        "successful_attempts": successful,
        "failed_attempts": len(attempts) - successful,
        "first_call_latency": latency_stats(first),
        "subsequent_call_latency": latency_stats(subsequent),
    }


def package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def ffmpeg_version() -> str | None:
    executable = shutil.which("ffmpeg")
    if executable is None:
        return None
    try:
        info = subprocess.run(
            [executable, "-version"], capture_output=True, text=True, check=True, timeout=5
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return next(iter(info.stdout.splitlines()), None)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path, nargs="+", help="Local PCM WAV files in run order")
    parser.add_argument("--manifest", type=Path, help="JSON map of WAV paths to references")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="MLX model repository or directory")
    parser.add_argument("--language", default=DEFAULT_LANGUAGE, help="Whisper language code")
    parser.add_argument("--repeat", type=int, default=1, help="Trials per WAV")
    parser.add_argument("--output", type=Path, help="Write JSON to a new file instead of stdout")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be at least 1")
    paths = [path.absolute() for path in args.wav]
    try:
        references = load_references(args.manifest) if args.manifest else {}
    except (OSError, ValueError) as exc:
        parser.error(f"Could not load manifest: {exc}")
    if args.manifest:
        missing = [str(path) for path in paths if path.resolve() not in references]
        if missing:
            parser.error(f"Missing manifest transcripts for: {', '.join(missing)}")
    # Match resolved manifest keys while preserving the user's WAV path for validation.
    selected_references = {
        path: references[path.resolve()] for path in paths if path.resolve() in references
    }

    started = datetime.now(UTC).isoformat()
    model_path = Path(args.model).expanduser()
    local_model = model_path.is_dir()
    model = str(model_path.resolve()) if local_model else args.model
    recognizer = MLXWhisperRecognizer(model=model, language=args.language)
    attempts = run_trials(recognizer, paths, selected_references, args.repeat)
    report = {
        "schema_version": 1,
        "started_at": started,
        "environment": {
            "os": platform.system(),
            "os_version": platform.mac_ver()[0] or platform.release(),
            "architecture": platform.machine(),
            "logical_cpu_count": os.cpu_count(),
            "python": platform.python_version(),
            "mlx": package_version("mlx"),
            "mlx_whisper": package_version("mlx-whisper"),
            "ffmpeg": ffmpeg_version(),
        },
        "configuration": {
            "model": model,
            "language": args.language,
            "temperature": 0.0,
            "repeat": args.repeat,
            "wav_paths": [str(path) for path in paths],
            "manifest": str(args.manifest.resolve()) if args.manifest else None,
            "model_download_timing": "excluded_local_model" if local_model else "may_be_included",
        },
        "limitations": [
            "Small samples give unstable latency estimates. Repeats do not add speech diversity.",
            "The first call can include import and model load. A failed first call leaves "
            "first-call latency unavailable and later calls may still initialize the model.",
        ],
        "summary": summarize(attempts),
        "attempts": [asdict(attempt) for attempt in attempts],
    }
    output = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    try:
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as destination:
                destination.write(output)
        else:
            sys.stdout.write(output)
    except OSError as exc:
        print(f"Could not write report: {exc}", file=sys.stderr)
        return 2
    return int(any(attempt.error is not None for attempt in attempts))


if __name__ == "__main__":
    raise SystemExit(main())
