#!/usr/bin/env python3
"""Record a fixed duration of microphone audio as a new mono PCM WAV."""

import argparse
import math
import sys
from pathlib import Path
from time import monotonic

from echothread.audio import AudioError, AudioStreamError, CaptureConfig, PCM
from echothread.audio.pcm import resample_pcm, write_pcm_wav
from echothread.audio.sounddevice_backend import SoundDeviceCapture


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--device", type=int, help="Input device index")
    parser.add_argument("--device-rate", type=int, help="Capture rate; defaults to device default rate")
    parser.add_argument("--sample-rate", type=int, default=16000, help="Saved WAV rate")
    parser.add_argument("--frame-ms", type=int, default=20)
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or args.seconds <= 0 or args.sample_rate <= 0:
        parser.error("Duration must be finite and positive, and WAV rate must be positive.")
    if args.output.suffix.lower() != ".wav" or args.output.exists() or args.output.is_symlink():
        parser.error("Output must be a new .wav file.")

    try:
        capture = SoundDeviceCapture(CaptureConfig(args.device_rate, args.frame_ms, device=args.device))
        try:
            format = capture.start()
            target_bytes = max(1, round(args.seconds * format.sample_rate)) * format.frame_bytes
            deadline = monotonic() + args.seconds + 5
            print(f"Recording at {format.sample_rate} Hz. Target WAV rate: {args.sample_rate} Hz.", flush=True)
            data = bytearray()
            while len(data) < target_bytes:
                frame = capture.read()
                if frame is not None:
                    data.extend(frame.pcm.data[:target_bytes - len(data)])
                if monotonic() >= deadline:
                    raise AudioStreamError("Capture timed out before receiving the requested audio.")
        finally:
            capture.stop()
        stats = capture.stats
        print(f"Capture blocks: {stats.received_blocks}; queue drops: {stats.dropped_blocks}; "
              f"device overflows: {stats.device_overflows}")
        if stats.device_overflows or stats.dropped_blocks:
            raise AudioStreamError("Capture lost audio; no recording was saved.")
        pcm = resample_pcm(PCM(bytes(data), format), args.sample_rate)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        info = write_pcm_wav(args.output, pcm)
        print(f"Saved {args.output} ({info.duration_seconds:.3f} s, {info.sample_rate} Hz, mono).")
    except KeyboardInterrupt:
        print("Recording interrupted.", file=sys.stderr)
        return 130
    except (AudioError, ValueError, OSError, ImportError) as exc:
        print(f"Recording failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
