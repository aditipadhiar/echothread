#!/usr/bin/env python3
"""Play a local PCM WAV with optional explicit sample-rate conversion."""

import argparse
import sys
import wave
from pathlib import Path

from echothread.audio import AudioError
from echothread.audio.pcm import read_pcm_wav, resample_pcm
from echothread.audio.sounddevice_backend import SoundDeviceBackend, SoundDevicePlayback


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--device", type=int, help="Output device index")
    rates = parser.add_mutually_exclusive_group()
    rates.add_argument("--device-rate", type=int, help="Convert audio to this rate before playing")
    rates.add_argument("--native-rate", action="store_true", help="Convert to the device's default rate")
    args = parser.parse_args()

    backend = SoundDeviceBackend()
    try:
        pcm = read_pcm_wav(args.wav)
        device = backend.select("output", args.device)
        rate = backend.native_rate(device) if args.native_rate else args.device_rate
        if rate is not None and rate != pcm.format.sample_rate:
            print(f"Converting {pcm.format.sample_rate} Hz to {rate} Hz.")
            pcm = resample_pcm(pcm, rate)
        playback = SoundDevicePlayback(backend)
        try:
            playback.start(pcm, device=device.index)
            result = playback.wait()
        finally:
            playback.stop()
        print(f"Completed: {result.completed}; output underflows: {result.underflows}.")
        return int(not result.completed or result.underflows > 0)
    except KeyboardInterrupt:
        print("Playback interrupted.", file=sys.stderr)
        return 130
    except (AudioError, ValueError, OSError, ImportError, wave.Error) as exc:
        print(f"Playback failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
