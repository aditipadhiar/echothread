#!/usr/bin/env python3
"""Benchmark local Silero VAD on 16 kHz mono PCM WAV files."""

import argparse
import json
import sys
import wave
from dataclasses import asdict, dataclass, field
from pathlib import Path
from time import perf_counter

from benchmark_stt import latency_stats, package_version
from echothread.audio import PCM, AudioFrame
from echothread.audio.pcm import read_pcm_wav
from echothread.evaluation.metrics import real_time_factor
from echothread.vad import Detection, VADConfig, VADError, VADInputError, VoiceActivityDetector
from echothread.vad.silero import DEFAULT_MODEL, SAMPLE_RATE, WINDOW_SAMPLES, SileroVAD
from echothread.vad.windows import WindowAccumulator


@dataclass(slots=True)
class Attempt:
    path: str
    repeat: int
    detections: list[Detection] = field(default_factory=list)
    audio_seconds: float | None = None
    trailing_samples: int = 0
    total_seconds: float = 0.0
    real_time_factor: float | None = None
    error: str | None = None


def analyze(detector: VoiceActivityDetector, path: Path, repeat: int) -> Attempt:
    attempt = Attempt(str(path), repeat)
    accumulator = WindowAccumulator(SAMPLE_RATE, WINDOW_SAMPLES)
    started = perf_counter()
    try:
        detector.reset()
        pcm = read_pcm_wav(path)
        attempt.audio_seconds = pcm.duration_seconds
        if pcm.format != accumulator.format:
            raise VADInputError("Benchmark requires 16 kHz mono signed 16-bit PCM WAV.")
        frame_bytes = 320 * pcm.format.frame_bytes
        for sequence, offset in enumerate(range(0, len(pcm.data), frame_bytes)):
            frame = AudioFrame(sequence, 0.0, PCM(pcm.data[offset:offset + frame_bytes], pcm.format))
            for window in accumulator.push(frame):
                attempt.detections.append(detector.detect(window))
        if not attempt.detections:
            raise VADInputError("Audio contains less than one full 32 ms window.")
    except (VADError, OSError, ValueError, wave.Error) as exc:
        attempt.error = str(exc)
    finally:
        attempt.trailing_samples = accumulator.finish()
        attempt.total_seconds = perf_counter() - started
    if attempt.error is None and attempt.audio_seconds is not None:
        attempt.real_time_factor = real_time_factor(attempt.total_seconds, attempt.audio_seconds)
    return attempt


def summarize(attempts: list[Attempt]) -> dict:
    detections = [detection for attempt in attempts for detection in attempt.detections]
    latencies = [d.inference_seconds for d in detections]
    speech = sum(d.is_speech for d in detections)
    failed = sum(attempt.error is not None for attempt in attempts)
    return {
        "successful_attempts": len(attempts) - failed,
        "failed_attempts": failed,
        "total_processing_seconds": sum(attempt.total_seconds for attempt in attempts),
        "speech_windows": speech,
        "non_speech_windows": len(detections) - speech,
        "first_observed_inference_seconds": latencies[0] if latencies else None,
        "subsequent_inference": latency_stats(latencies[1:]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", nargs="+", type=Path)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--output", type=Path, help="Optional new JSON report")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be at least 1")
    if args.output is not None and (args.output.exists() or args.output.is_symlink()):
        parser.error("--output must name a new file")
    try:
        detector = SileroVAD(args.model, VADConfig(args.threshold))
        started = perf_counter()
        detector.prepare()
        initialization = perf_counter() - started
    except (VADError, ValueError) as exc:
        parser.error(str(exc))
    attempts = [
        analyze(detector, path, repeat)
        for repeat in range(1, args.repeat + 1) for path in args.wav
    ]
    summary = summarize(attempts)
    report = {
        "schema_version": 1,
        "configuration": {
            "model": str(args.model), "threshold": args.threshold, "repeat": args.repeat,
            "sample_rate": SAMPLE_RATE, "window_samples": WINDOW_SAMPLES,
            "onnxruntime": package_version("onnxruntime"), "provider": "CPUExecutionProvider",
        },
        "session_initialization_seconds": initialization,
        "summary": summary,
        "attempts": [
            {
                **asdict(attempt),
                "speech_windows": sum(d.is_speech for d in attempt.detections),
                "non_speech_windows": sum(not d.is_speech for d in attempt.detections),
            }
            for attempt in attempts
        ],
    }
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    try:
        if args.output is None:
            print(payload, end="")
        else:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as output:
                output.write(payload)
            print(f"Report: {args.output}")
    except OSError as exc:
        print(f"Could not write report: {exc}", file=sys.stderr)
        return 2
    return int(summary["failed_attempts"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
