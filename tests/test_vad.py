import struct
from pathlib import Path
from unittest.mock import Mock

import pytest

from echothread.audio import PCM, AudioFrame, PCMFormat
from echothread.vad import VADConfig, VADDiscontinuityError, VADInputError, VADModelError, VADWindow
from echothread.vad.silero import STATE_SHAPE, SileroVAD
from echothread.vad.windows import WindowAccumulator


def frame(sequence: int, samples: list[int], rate: int = 16000) -> AudioFrame:
    return AudioFrame(sequence, float(sequence) + 100, PCM(
        struct.pack(f"<{len(samples)}h", *samples), PCMFormat(rate),
    ))


@pytest.mark.parametrize("threshold", [-0.1, 1.1, float("nan"), float("inf"), True])
def test_threshold_validation(threshold: float) -> None:
    with pytest.raises(ValueError):
        VADConfig(threshold)


def test_accumulation_order_residual_and_sample_time() -> None:
    accumulator = WindowAccumulator(16000, 512)
    assert accumulator.push(frame(0, list(range(320)))) == []
    windows = accumulator.push(frame(1, list(range(320, 640))))
    windows += accumulator.push(frame(2, list(range(640, 960))))
    windows += accumulator.push(frame(3, list(range(960, 1280))))
    assert [w.sequence for w in windows] == [0, 1]
    assert [(w.start_seconds, w.end_seconds) for w in windows] == [(0, 0.032), (0.032, 0.064)]
    assert struct.unpack("<1024h", b"".join(w.pcm.data for w in windows)) == tuple(range(1024))
    assert accumulator.finish() == 256
    with pytest.raises(VADDiscontinuityError):
        accumulator.push(frame(4, [0]))
    accumulator.reset()
    assert accumulator.push(frame(0, [7] * 1024))[1].sequence == 1


@pytest.mark.parametrize("sequence", [0, 2])
def test_duplicate_or_missing_frame_requires_reset(sequence: int) -> None:
    accumulator = WindowAccumulator(16000, 512)
    accumulator.push(frame(0, [0] * 320))
    with pytest.raises(VADDiscontinuityError, match="Expected frame 1"):
        accumulator.push(frame(sequence, [1] * 320))
    with pytest.raises(VADDiscontinuityError, match="closed"):
        accumulator.push(frame(1, [1] * 320))
    assert accumulator.finish() == 320
    accumulator.reset()
    with pytest.raises(VADInputError, match="16000"):
        accumulator.push(frame(0, [0] * 320, 8000))


@pytest.fixture
def np():
    return pytest.importorskip("numpy")


def test_lazy_session_context_state_and_isolated_streams(np) -> None:
    session = Mock()
    session.run.side_effect = lambda _, inputs: (
        np.array([[0.5]], dtype=np.float32), inputs["state"] + np.float32(1),
    )
    factory = Mock(return_value=session)
    clock = iter([0., 0.25, 1., 1.5, 2., 2.25, 3., 3.25]).__next__
    vad = SileroVAD(Path("test.onnx"), VADConfig(0.5), session_factory=factory, clock=clock)
    other = SileroVAD(config=VADConfig(0.6), session_factory=lambda _: session, clock=clock)
    factory.assert_not_called()
    window = VADWindow(0, 0, frame(0, [-32768] * 448 + [16384] * 64).pcm)
    result = vad.detect(window)
    assert result.is_speech and result.probability == 0.5 and result.inference_seconds == 0.25
    first = session.run.call_args.args[1]
    assert first["input"].shape == (1, 576)
    assert first["input"].dtype == np.float32
    assert (first["input"][0, :64] == 0).all() and first["input"][0, 64] == -1
    assert first["sr"].shape == () and first["sr"].dtype == np.int64 and first["sr"].item() == 16000
    vad.detect(VADWindow(1, 512, frame(1, [0] * 512).pcm))
    second = session.run.call_args.args[1]
    assert (second["input"][0, :64] == 0.5).all()
    assert (second["state"] == 1).all()
    assert not other.detect(window).is_speech
    separate = session.run.call_args.args[1]
    assert (separate["input"][0, :64] == 0).all() and not separate["state"].any()
    vad.reset()
    vad.detect(window)
    assert not session.run.call_args.args[1]["state"].any()
    factory.assert_called_once_with(Path("test.onnx"))


def test_invalid_window_does_not_load_model() -> None:
    factory = Mock()
    vad = SileroVAD(session_factory=factory)
    for data in (frame(0, [0] * 320), frame(0, [0] * 512, 8000)):
        with pytest.raises(VADInputError):
            vad.detect(VADWindow(0, 0, data.pcm))
    with pytest.raises(VADDiscontinuityError):
        vad.detect(VADWindow(1, 512, frame(0, [0] * 512).pcm))
    factory.assert_not_called()


@pytest.mark.parametrize("fault", ["nan", "range", "shape", "dtype", "state", "runtime"])
def test_invalid_model_output_or_failure(np, fault: str) -> None:
    result = np.array([float("nan") if fault == "nan" else 1.1 if fault == "range" else 0.5],
                      dtype=np.float64 if fault == "dtype" else np.float32)
    state = np.zeros((2, 2, 128) if fault == "shape" else STATE_SHAPE, dtype=np.float32)
    if fault == "state":
        state.fill(float("inf"))
    session = Mock()
    session.run.return_value = result, state
    if fault == "runtime":
        session.run.side_effect = OSError("backend unavailable")
    vad = SileroVAD(session_factory=lambda _: session)
    window = VADWindow(0, 0, frame(0, [0] * 512).pcm)
    with pytest.raises(VADModelError):
        vad.detect(window)
    with pytest.raises(VADDiscontinuityError, match="Reset"):
        vad.detect(window)


def test_prepare_failure_has_context() -> None:
    vad = SileroVAD(session_factory=Mock(side_effect=FileNotFoundError("missing model")))
    with pytest.raises(VADModelError, match="missing model"):
        vad.prepare()
