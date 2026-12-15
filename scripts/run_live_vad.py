#!/usr/bin/env python3
"""Run diagnostic VAD on microphone frames without saving audio."""

import argparse
import math
import sys
from pathlib import Path
from time import monotonic

from echothread.audio import AudioCapture, AudioError, AudioFrame, CaptureConfig, PCM
from echothread.audio.sounddevice_backend import SoundDeviceCapture
from echothread.vad import VADConfig, VADDiscontinuityError, VADError, VoiceActivityDetector
from echothread.vad.silero import DEFAULT_MODEL, SAMPLE_RATE, WINDOW_SAMPLES, SileroVAD
from echothread.vad.windows import WindowAccumulator


def check_capture_loss(capture: AudioCapture) -> None:
    stats = capture.stats
    if stats.dropped_blocks or stats.device_overflows:
        raise VADDiscontinuityError(
            f"Capture discontinuity: queue drops={stats.dropped_blocks}, "
            f"device overflows={stats.device_overflows}."
        )


def run_live(capture: AudioCapture, detector: VoiceActivityDetector, seconds: float) -> int:
    accumulator = WindowAccumulator(SAMPLE_RATE, WINDOW_SAMPLES)
    frames = samples = speech = non_speech = 0
    detector.reset()
    try:
        try:
            format = capture.start()
            if format != accumulator.format:
                raise VADError("Live VAD requires 16 kHz mono PCM from the capture stream.")
            target = max(1, round(seconds * SAMPLE_RATE))
            deadline = monotonic() + seconds + 5
            print("Listening at 16 kHz mono. Press Ctrl+C to stop.", flush=True)
            while samples < target:
                check_capture_loss(capture)
                if monotonic() >= deadline:
                    raise VADError("Capture timed out before reaching the requested duration.")
                frame = capture.read()
                if frame is None:
                    continue
                check_capture_loss(capture)
                count = min(target - samples, frame.pcm.frame_count)
                if count != frame.pcm.frame_count:
                    pcm = PCM(frame.pcm.data[:count * format.frame_bytes], frame.pcm.format)
                    frame = AudioFrame(frame.sequence, frame.received_monotonic, pcm)
                windows = accumulator.push(frame)
                frames += 1
                samples += count
                for window in windows:
                    detection = detector.detect(window)
                    speech += detection.is_speech
                    non_speech += not detection.is_speech
                    print(
                        f"{detection.sequence} {detection.start_seconds:.3f}–{detection.end_seconds:.3f}s "
                        f"p={detection.probability:.3f} {'speech' if detection.is_speech else 'non-speech'}"
                    )
        finally:
            capture.stop()
        check_capture_loss(capture)
        if not speech + non_speech:
            raise VADError("Capture contained no complete 32 ms window.")
    finally:
        stats = capture.stats
        print(
            f"Consumed frames={frames}, backend blocks={stats.received_blocks}, "
            f"windows={speech + non_speech}, speech={speech}, non-speech={non_speech}, "
            f"trailing unclassified samples={accumulator.finish()}, "
            f"queue drops={stats.dropped_blocks}, device overflows={stats.device_overflows}."
        )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--device", type=int, help="Input device index")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("--seconds must be finite and positive")
    try:
        detector = SileroVAD(args.model, VADConfig(args.threshold))
        capture = SoundDeviceCapture(CaptureConfig(sample_rate=SAMPLE_RATE, device=args.device))
        detector.prepare()
        return run_live(capture, detector, args.seconds)
    except KeyboardInterrupt:
        print("Live VAD interrupted.", file=sys.stderr)
        return 130
    except (VADError, AudioError, ValueError) as exc:
        print(f"Live VAD failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
