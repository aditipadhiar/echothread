#!/usr/bin/env python3
"""Benchmark sequential local voice processing over one or more WAV inputs."""

import argparse
import json
import platform
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import mkdtemp

from _voice_pipeline_cli import (
    add_provider_options, build_pipeline, require_new_report, run_attempt, serialize_result,
    write_report,
)
from benchmark_stt import ffmpeg_version, latency_stats, load_references, package_version
from echothread.evaluation.metrics import character_error_rate, word_error_rate
from echothread.llm import LLMError
from echothread.voice_pipeline import Stage, VoicePipeline, VoiceResult


@dataclass(frozen=True, slots=True)
class Attempt:
    sample: int
    repeat: int
    first_observed: bool
    result: VoiceResult
    reference: str | None
    wer: float | None
    cer: float | None


def run_trials(
    pipeline: VoicePipeline, args: argparse.Namespace, paths: list[Path],
    references: dict[Path, str], run_dir: Path,
) -> list[Attempt]:
    attempts: list[Attempt] = []
    for repeat in range(1, args.repeat + 1):
        for sample, path in enumerate(paths, start=1):
            target = run_dir / f"sample-{sample:02d}-repeat-{repeat:02d}.wav"
            result = run_attempt(pipeline, args, path, target)
            reference = references.get(path.resolve())
            text = result.transcription.text if result.transcription is not None else None
            score = reference is not None and isinstance(text, str)
            attempts.append(Attempt(
                sample, repeat, not attempts, result, reference,
                word_error_rate(reference, text) if score else None,
                character_error_rate(reference, text) if score else None,
            ))
    return attempts


def summarize(attempts: list[Attempt]) -> dict:
    successful = [attempt for attempt in attempts if attempt.result.status == "success"]
    first = [attempt.result for attempt in successful if attempt.first_observed]
    subsequent = [attempt.result for attempt in successful if not attempt.first_observed]
    return {
        "successful_attempts": len(successful),
        "failed_attempts": len(attempts) - len(successful),
        "first_observed_total_latency": latency_stats([result.timings.total_seconds for result in first]),
        "subsequent_total_latency": latency_stats([result.timings.total_seconds for result in subsequent]),
        "subsequent_stage_latencies": {
            stage: latency_stats([result.timings.stage_seconds[stage] for result in subsequent])
            for stage in Stage
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", nargs="+", type=Path, help="Input WAV paths in benchmark order")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--manifest", type=Path, help="JSON map from WAV paths to reference transcripts")
    parser.add_argument("--wav-dir", type=Path, default=Path("artifacts/voice-pipeline"))
    parser.add_argument("--output", type=Path, help="Optional new JSON benchmark report")
    add_provider_options(parser)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be at least 1")
    require_new_report(parser, args.output)
    try:
        paths = [path.absolute() for path in args.wav]
        unique = len({path.resolve() for path in paths})
        references = load_references(args.manifest) if args.manifest else {}
        pipeline, configuration = build_pipeline(args)
        args.wav_dir.mkdir(parents=True, exist_ok=True)
        run_dir = Path(mkdtemp(prefix="run-", dir=args.wav_dir))
    except (ValueError, OSError, LLMError) as exc:
        parser.error(str(exc))

    started = datetime.now(UTC).isoformat()
    attempts = run_trials(pipeline, args, paths, references, run_dir)
    report = {
        "schema_version": 1,
        "started_at": started,
        "environment": {
            "system": platform.system(),
            "os_version": platform.mac_ver()[0] or platform.release(),
            "architecture": platform.machine(),
            "python": platform.python_version(),
            "mlx_whisper": package_version("mlx-whisper"),
            "kokoro_onnx": package_version("kokoro-onnx"),
            "onnxruntime": package_version("onnxruntime"),
            "ffmpeg": ffmpeg_version(),
        },
        "configuration": {
            **configuration, "repeat": args.repeat, "wav_paths": [str(path) for path in paths],
            "manifest": str(args.manifest) if args.manifest is not None else None,
            "wav_dir": str(run_dir),
        },
        "unique_audio_samples": unique,
        "summary": summarize(attempts),
        "attempts": [
            {
                "sample": attempt.sample, "repeat": attempt.repeat, "first_observed": attempt.first_observed,
                "reference": attempt.reference, "wer": attempt.wer, "cer": attempt.cer,
                "response_quality_manual_review": (
                    attempt.result.response is not None
                    and isinstance(attempt.result.response.text, str)
                    and bool(attempt.result.response.text.strip())
                ),
                "result": serialize_result(attempt.result),
            }
            for attempt in attempts
        ],
    }
    try:
        if args.output is not None:
            write_report(args.output, report)
            print(f"Report: {args.output}")
        else:
            print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    except OSError as exc:
        print(f"Could not write report: {exc}", file=sys.stderr)
        return 2
    return int(any(attempt.result.status == "failure" for attempt in attempts))


if __name__ == "__main__":
    raise SystemExit(main())
