#!/usr/bin/env python3
"""List local audio devices and their default rates."""

import sys

from echothread.audio import AudioError
from echothread.audio.sounddevice_backend import SoundDeviceBackend


def main() -> int:
    try:
        devices = SoundDeviceBackend().devices()
        if not devices:
            print("No audio devices available.")
        for device in devices:
            defaults = " ".join(label for label, enabled in (
                ("default-input", device.default_input), ("default-output", device.default_output),
            ) if enabled)
            print(
                f"{device.index}: {device.name} ({device.host_api}) "
                f"inputs={device.input_channels} outputs={device.output_channels} "
                f"default-rate={device.default_sample_rate:g} Hz {defaults}"
            )
    except AudioError as exc:
        print(exc, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
