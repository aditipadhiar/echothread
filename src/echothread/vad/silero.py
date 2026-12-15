"""Silero v6.2 ONNX inference for a single 16 kHz stream."""

from collections.abc import Callable
from pathlib import Path
from time import perf_counter
from typing import Protocol

from echothread.audio import PCMFormat
from echothread.vad import (
    Detection, VADConfig, VADDiscontinuityError, VADInputError, VADModelError, VADWindow,
)

SAMPLE_RATE = 16000
WINDOW_SAMPLES = 512
CONTEXT_SAMPLES = 64
STATE_SHAPE = (2, 1, 128)
DEFAULT_MODEL = Path("models/silero-vad-v6.2/silero_vad.onnx")


class _Session(Protocol):
    def run(self, output_names: list[str] | None, inputs: dict) -> list: ...


def _create_session(path: Path) -> _Session:
    if not path.is_file():
        raise FileNotFoundError(f"Model not found at {path}. See docs/vad.md for acquisition.")
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


class SileroVAD:
    def __init__(
        self, model: Path = DEFAULT_MODEL, config: VADConfig = VADConfig(), *,
        session_factory: Callable[[Path], _Session] = _create_session,
        clock: Callable[[], float] = perf_counter,
    ) -> None:
        self.model = model
        self.config = config
        self._session_factory = session_factory
        self._clock = clock
        self._session: _Session | None = None
        self.reset()

    def prepare(self) -> None:
        """Load the local session explicitly when setup timing needs isolation."""
        if self._session is None:
            try:
                self._session = self._session_factory(self.model)
            except (ImportError, OSError) as exc:
                raise VADModelError(f"Could not load Silero ONNX or its runtime: {exc}") from exc
            except Exception as exc:
                raise VADModelError(f"Could not initialize the Silero ONNX session: {exc}") from exc

    def reset(self) -> None:
        """Clear stream state while retaining any loaded inference session."""
        self._state = self._context = None
        self._next = 0
        self._broken = False

    def detect(self, window: VADWindow) -> Detection:
        if window.pcm.format != PCMFormat(SAMPLE_RATE) or window.pcm.frame_count != WINDOW_SAMPLES:
            raise VADInputError(f"Silero requires {WINDOW_SAMPLES} mono PCM samples at {SAMPLE_RATE} Hz.")
        if (
            self._broken or type(window.sequence) is not int or type(window.start_sample) is not int
            or window.sequence != self._next or window.start_sample != self._next * WINDOW_SAMPLES
        ):
            self._broken = True
            raise VADDiscontinuityError("Nonconsecutive VAD window. Reset before starting a new stream.")
        self.prepare()
        try:
            import numpy as np
        except ImportError as exc:
            raise VADModelError("NumPy is required. Install EchoThread's vad extra.") from exc
        samples = np.frombuffer(window.pcm.data, dtype="<i2").astype(np.float32) / 32768.0
        state = self._state if self._state is not None else np.zeros(STATE_SHAPE, dtype=np.float32)
        context = (
            self._context if self._context is not None else np.zeros((1, CONTEXT_SAMPLES), dtype=np.float32)
        )
        inputs = {
            "input": np.concatenate((context, samples.reshape(1, -1)), axis=1),
            "state": state,
            "sr": np.array(SAMPLE_RATE, dtype=np.int64),
        }
        try:
            started = self._clock()
            output, next_state = self._session.run(None, inputs)
            duration = self._clock() - started
        except Exception as exc:
            self._broken = True
            raise VADModelError(f"Silero ONNX inference failed: {exc}") from exc
        if (
            not isinstance(output, np.ndarray) or output.dtype != np.float32 or output.size != 1
            or not isinstance(next_state, np.ndarray) or next_state.dtype != np.float32
            or next_state.shape != STATE_SHAPE or not np.isfinite(next_state).all()
        ):
            self._broken = True
            raise VADModelError("Silero returned an invalid probability or recurrent state tensor.")
        probability = float(output.item())
        if not 0 <= probability <= 1:
            self._broken = True
            raise VADModelError("Silero returned a non-finite or out-of-range probability.")
        self._state = next_state.copy()
        self._context = inputs["input"][:, -CONTEXT_SAMPLES:].copy()
        self._next += 1
        return Detection(
            window.sequence, window.start_seconds, window.end_seconds,
            probability, probability >= self.config.threshold, duration,
        )
