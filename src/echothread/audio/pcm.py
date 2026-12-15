"""Validated PCM WAV I/O and offline sample-rate conversion."""

import wave
from math import gcd
from pathlib import Path
from tempfile import TemporaryDirectory

from echothread.audio import PCM, PCMFormat
from echothread.audio.wav import AudioMetadata, AudioValidationError, inspect_wav


def read_pcm_wav(path: Path) -> PCM:
    metadata = inspect_wav(path)
    with wave.open(str(path), "rb") as source:
        if source.getsampwidth() != 2 or metadata.channels not in (1, 2):
            raise AudioValidationError("Playback requires a mono or stereo 16-bit PCM WAV.")
        return PCM(
            source.readframes(source.getnframes()),
            PCMFormat(metadata.sample_rate, metadata.channels),
        )


def write_pcm_wav(path: Path, pcm: PCM) -> AudioMetadata:
    """Write and validate a new file before publishing it without replacement."""
    if path.suffix.lower() != ".wav":
        raise AudioValidationError("Recording path must end in .wav.")
    with TemporaryDirectory(prefix=".recording-", dir=path.parent) as directory:
        staged = Path(directory) / "capture.wav"
        with wave.open(str(staged), "wb") as output:
            output.setparams((pcm.format.channels, 2, pcm.format.sample_rate, 0, "NONE", "not compressed"))
            output.writeframes(pcm.data)
        metadata = inspect_wav(staged)
        path.hardlink_to(staged)
    return metadata


def resample_pcm(pcm: PCM, sample_rate: int) -> PCM:
    """Convert whole PCM clips with a polyphase filter outside audio callbacks."""
    target = PCMFormat(sample_rate, pcm.format.channels)
    if pcm.format == target:
        return pcm
    from numpy import frombuffer
    from scipy.signal import resample_poly

    divisor = gcd(target.sample_rate, pcm.format.sample_rate)
    samples = frombuffer(pcm.data, dtype="<i2").reshape(-1, pcm.format.channels).astype(float)
    converted = resample_poly(samples, target.sample_rate // divisor, pcm.format.sample_rate // divisor)
    return PCM(converted.round().clip(-32768, 32767).astype("<i2").tobytes(), target)
