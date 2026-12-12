"""Local Kokoro-82M inference through kokoro-onnx."""

import math
import sys
from array import array
from collections.abc import Callable, Iterable
from numbers import Real
from pathlib import Path
from time import perf_counter
from typing import Protocol

from echothread.tts import SynthesisError, SynthesisRequest, SynthesisResult

DEFAULT_MODEL = Path("models/kokoro-82m/kokoro-v1.0.onnx")
DEFAULT_VOICES = DEFAULT_MODEL.with_name("voices-v1.0.bin")
DEFAULT_VOICE = "af_heart"
NATIVE_SAMPLE_RATE = 24000


class _KokoroEngine(Protocol):
    def create(
        self, text: str, *, voice: str, speed: float, lang: str
    ) -> tuple[Iterable[float], int]: ...


def _load_engine(model_path: Path, voices_path: Path) -> _KokoroEngine:
    from kokoro_onnx import Kokoro

    return Kokoro(str(model_path), str(voices_path))


def _encode_pcm16(samples: Iterable[float]) -> bytes:
    """Validate mono samples and clip finite amplitudes to full-scale PCM."""
    pcm = array("h")
    for sample in samples:
        if isinstance(sample, bool) or not isinstance(sample, Real) or not math.isfinite(sample):
            raise SynthesisError("Kokoro returned non-finite or invalid mono audio samples.")
        pcm.append(max(-32768, min(32767, round(max(-1.0, min(1.0, sample)) * 32768))))
    if not pcm:
        raise SynthesisError("Kokoro returned empty audio. Try text containing spoken words.")
    if sys.byteorder != "little":
        pcm.byteswap()
    return pcm.tobytes()


class KokoroSynthesizer:
    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL,
        voices_path: Path | None = None,
        *,
        engine_factory: Callable[[Path, Path], _KokoroEngine] = _load_engine,
    ) -> None:
        self.model_path = model_path.expanduser().absolute()
        self.voices_path = (
            voices_path if voices_path is not None else model_path.with_name(DEFAULT_VOICES.name)
        ).expanduser().absolute()
        self._engine_factory = engine_factory
        self._engine: _KokoroEngine | None = None

    def synthesize(self, request: SynthesisRequest) -> SynthesisResult:
        if not 0.5 <= request.speed <= 2.0:
            raise ValueError("Kokoro speed must be between 0.5 and 2.0.")
        if self._engine is None:
            for label, path in (("model", self.model_path), ("voice pack", self.voices_path)):
                if not path.is_file():
                    raise SynthesisError(f"Kokoro {label} is missing at {path}. See docs/tts.md.")

        started = perf_counter()
        if self._engine is None:
            try:
                self._engine = self._engine_factory(self.model_path, self.voices_path)
            except ImportError as exc:
                raise SynthesisError("Install the TTS extra with pip install -e '.[tts]'.") from exc
            except Exception as exc:
                raise SynthesisError(f"Could not initialize Kokoro from local assets: {exc}") from exc
        try:
            samples, sample_rate = self._engine.create(
                request.text.strip(),
                voice=request.voice.strip(),
                speed=request.speed,
                lang=request.language.strip(),
            )
        except Exception as exc:
            raise SynthesisError(f"Kokoro synthesis failed for voice {request.voice!r}: {exc}") from exc
        elapsed = perf_counter() - started

        if sample_rate != NATIVE_SAMPLE_RATE:
            raise SynthesisError(f"Kokoro returned {sample_rate!r} Hz, expected {NATIVE_SAMPLE_RATE} Hz.")
        try:
            pcm = _encode_pcm16(samples)
        except (TypeError, OverflowError) as exc:
            raise SynthesisError("Kokoro returned invalid mono audio.") from exc
        return SynthesisResult(
            pcm, NATIVE_SAMPLE_RATE, str(self.model_path), request.voice.strip(), elapsed
        )
