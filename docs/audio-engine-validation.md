# Phase 2.1 audio hardware validation

Phase 2.1 is complete. The user verified direct microphone capture and direct speaker playback on the Apple M1 MacBook Pro with 16 GB unified memory. The retained WAV passed programmatic validation. Capture and playback were exercised separately.

## Environment and backend

The local environment reported macOS 26.5.2 on arm64, Python 3.12.14, sounddevice 0.5.6, and PortAudio `V19.7.0-devel, revision unknown`. The macOS backend uses sounddevice raw PCM streams through PortAudio and Core Audio.

The recording diagnostic defaults to 20 ms capture blocks at the selected device's advertised default rate and saves 16 kHz mono PCM. The playback diagnostic reads the WAV and can convert explicitly to the selected device's advertised default rate. The source file establishes the saved WAV format. The actual capture and playback device rates and the live command arguments were not retained.

## Programmatic verification

The existing WAV validator checked the retained file for valid, nonempty PCM audio. Python's WAV reader verified the stored frame count and sample width. The file was inspected without opening a microphone or speaker stream.

| Field | Verified value |
| --- | --- |
| Recording | `recordings/audio-engine-smoke.wav` |
| Format | Valid, uncompressed signed 16-bit PCM WAV |
| Sample rate | 16,000 Hz |
| Channels | 1 (mono) |
| Sample width | 2 bytes (16 bits) |
| Sample frames | 80,000 |
| Actual duration | 5.000 s (80,000 ÷ 16,000) |

## User-reported hardware and listening results

| Check | User report |
| --- | --- |
| Microphone recording | Completed successfully |
| Voice audibility | Clearly audible |
| Distortion or crackling | None noticeable |
| Missing or truncated words | None noticed |
| Playback speed | Sounded normal |
| Speaker playback | Completed without errors |

This is a subjective listening assessment of the tested recording, without a formal audio quality benchmark. Device names, actual device stream rates, queue drops, input overflows, output underflows, and hardware latency were not independently verified. The retained WAV alone cannot establish those metrics.

## Reproduce

In a regular Mac terminal, use a fresh output filename and allow microphone access if prompted. These commands are the diagnostic reproduction procedure. [Audio engine setup](audio-engine.md)

```sh
.venv/bin/python -m pip install -e '.[audio]'
.venv/bin/python scripts/audio_devices.py
.venv/bin/python scripts/record_audio.py recordings/audio-engine-reproduction.wav --seconds 5
.venv/bin/python scripts/play_audio.py recordings/audio-engine-reproduction.wav --native-rate
```

## Deterministic validation and scope

All 140 deterministic tests passed using mocked devices and synthetic audio where applicable. `pip check`, compilation, and whitespace checks passed. The five historical benchmark checksums and the `v0.1.0` tag were verified, and the retained recording is Git-ignored.

Continuous conversation and full-duplex audio remain unimplemented. VAD and interruption handling are upcoming. Real-time conversational latency and time to first audio remain unmeasured.
