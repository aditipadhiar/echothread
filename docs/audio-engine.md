# Audio capture and playback

Phase 2.1 adds standalone local audio I/O. `echothread.audio` defines capture and playback interfaces, PCM format and frame types, device metadata, and audio errors. The sounddevice adapter implements the interfaces through PortAudio and Core Audio on macOS. The backend can be injected for tests. Importing the package opens no streams and does not load sounddevice.

## Backend and installation

Sounddevice 0.5.6 publishes a universal2 macOS wheel, supports Python 3.12, and uses CFFI, which publishes native CPython 3.12 macOS arm64 wheels. The macOS sounddevice wheel supplies PortAudio. The raw streams work with PCM buffers directly. Sounddevice is MIT licensed, and PortAudio uses a permissive license. [Sounddevice release](https://pypi.org/project/sounddevice/0.5.6/) · [Installation guide](https://python-sounddevice.readthedocs.io/en/latest/installation.html) · [CFFI wheels](https://pypi.org/project/cffi/) · [PortAudio license](https://github.com/PortAudio/portaudio/blob/master/LICENSE.txt)

From the EchoThread root in a regular Mac terminal:

```sh
.venv/bin/python -m pip install -e '.[audio]'
.venv/bin/python -m pip check
.venv/bin/python scripts/audio_devices.py
```

The optional `audio` extra reuses NumPy and SciPy already present in the Phase 1 environment for offline conversion. Sounddevice 0.5.6 and PortAudio V19.7.0-devel were verified in the local environment after the user completed hardware testing. PortAudio errors during microphone startup may indicate a disconnected or busy device or denied microphone permission. In macOS **System Settings → Privacy & Security → Microphone**, allow the terminal app or launcher you use, and respond to the first-use prompt if macOS presents one. [Apple microphone permissions](https://support.apple.com/en-lamr/102071)

## Device discovery, recording, and playback

The device list shows numeric indices, host APIs, channel limits, advertised default sample rates, and default input/output markers. Use `--device INDEX` to select a device explicitly. Indices can change when devices reconnect. The adapter checks the combination of rate, direction, channel count, and sample type through PortAudio before opening a stream.

```sh
.venv/bin/python scripts/audio_devices.py
.venv/bin/python scripts/record_audio.py recordings/audio-engine-smoke.wav --seconds 5
.venv/bin/python scripts/play_audio.py recordings/audio-engine-smoke.wav --native-rate
```

Recording uses mono signed 16-bit PCM. It captures at the device's advertised default rate unless `--device-rate` is given and saves a 16 kHz WAV unless `--sample-rate` is given. To request direct 16 kHz capture, use `--device-rate 16000` and let the capability check confirm it. Use a new filename for each recording. The recorder validates the WAV before publishing it and refuses to replace an existing file.

Kokoro output remains native 24 kHz mono. The player accepts mono or stereo signed 16-bit PCM WAV and tries its original rate by default. If the output device rejects that rate, use `--native-rate` to convert to its advertised default rate or `--device-rate HZ` to request another validated rate. The advertised default rate is a stream selection hint. It does not identify the physical hardware clock or rule out conversion inside Core Audio.

Resampling is explicit and uses a polyphase filter outside the audio callback. Equal-rate requests reuse the original PCM. The diagnostic CLIs hold complete clips in memory and are intended for short recordings and replies.

## Buffering and lifecycle

Capture requests 20 ms blocks by default. Each callback makes a PCM copy, timestamps callback receipt with a monotonic clock, assigns a sequence number, and tries a nonblocking insertion into a bounded FIFO. The default queue holds 50 blocks. It keeps earlier audio and drops an incoming block when full, exposing sequence gaps and a queue-drop count. PortAudio input overflow flags are counted separately. The diagnostic recorder rejects captures with either type of reported loss.

Playback feeds PCM through the output callback, pads the last partial block with silence, and waits for PortAudio to signal completion. It reports output underflows separately from completion. Stopping an active output stream aborts it and closes the handle. Both CLIs close streams on normal return, errors, or Ctrl+C. Failed setup and stream operations produce audio-specific errors. Callback timestamps describe software receipt, and playback completion describes the PortAudio stream. Neither measures acoustic latency.

## Tests and limitations

```sh
.venv/bin/python -m pytest --ignore=tests/integration
ECHOTHREAD_TEST_MIC=1 .venv/bin/python -m pytest tests/integration/test_live_audio.py -k microphone
ECHOTHREAD_TEST_SPEAKER=1 .venv/bin/python -m pytest tests/integration/test_live_audio.py -k speaker
```

The default suite uses mock streams and synthetic PCM. The opt-in microphone test reads one block, and the speaker test plays a quiet tone. Listen during playback to verify the output device. Phase 2.1 is complete. The user verified live microphone capture and audible speaker playback in separate runs. Continuous conversation and full-duplex audio remain unimplemented. VAD, endpoint detection, incremental inference, and interruption handling remain future work. Real-time conversational latency remains unmeasured. [Hardware validation report](audio-engine-validation.md)
