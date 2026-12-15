import pytest

from echothread.audio import PCM, PCMFormat
from echothread.vad import Detection, VADDiscontinuityError, VADWindow
from echothread.vad.endpoint import EndpointConfig, EndpointDetector, EndpointState


def window(index, speech):
    w = VADWindow(index, index * 512, PCM(bytes([index % 256]) * 1024, PCMFormat(16000)))
    return w, Detection(index, w.start_seconds, w.end_seconds, float(speech), speech, 0)


def test_effective_defaults() -> None:
    assert EndpointConfig().effective_windows() == {
        "onset": 3, "pre_roll": 10, "minimum": 8, "silence": 25, "maximum": 937, "timeout": 469,
    }


def test_pauses_preroll_and_endpoint() -> None:
    endpoint = EndpointDetector(EndpointConfig(
        onset_ms=64, pre_roll_ms=64, min_speech_ms=96, silence_ms=96,
    ))
    pattern = [False] * 5 + [True, True, False, False, True, False, False, False]
    turns = []
    for index, speech in enumerate(pattern):
        turns.append(endpoint.push(*window(index, speech)))
        if index == 5:
            assert endpoint.state == EndpointState.WAITING
        if index in (6, 9):
            assert endpoint.state == EndpointState.ACTIVE
        if index in (7, 8):
            assert endpoint.state == EndpointState.TRAILING
    assert turns[:-1] == [None] * 12
    turn = turns[-1]
    assert turn.start_seconds == 3 * 0.032
    assert turn.end_seconds == 13 * 512 / 16000
    assert turn.reason == "silence" and turn.confirmation_delay_seconds == 0.096
    assert turn.pcm.data == b"".join(window(i, False)[0].pcm.data for i in range(3, 13))


def test_short_speech_rejected_then_timeout() -> None:
    endpoint = EndpointDetector(EndpointConfig(
        onset_ms=32, pre_roll_ms=0, min_speech_ms=96, silence_ms=64, initial_timeout_ms=160,
    ))
    for index, speech in enumerate([True, False, False, False, False]):
        assert endpoint.push(*window(index, speech)) is None
    assert endpoint.state == EndpointState.TIMED_OUT


def test_maximum_includes_preroll_and_reset() -> None:
    endpoint = EndpointDetector(EndpointConfig(
        onset_ms=32, pre_roll_ms=64, min_speech_ms=64, silence_ms=160, max_utterance_ms=128,
    ))
    for index, speech in enumerate([False, False, True]):
        assert endpoint.push(*window(index, speech)) is None
    turn = endpoint.push(*window(3, True))
    assert turn.reason == "maximum" and turn.pcm.frame_count == 2048
    assert turn.confirmation_delay_seconds is None
    with pytest.raises(VADDiscontinuityError):
        endpoint.push(*window(4, True))
    endpoint.reset()
    assert endpoint.push(*window(0, False)) is None
    with pytest.raises(VADDiscontinuityError):
        endpoint.push(*window(2, False))
    assert endpoint.state == EndpointState.DISCONTINUOUS


@pytest.mark.parametrize("settings", [
    {"onset_ms": 0}, {"pre_roll_ms": -1}, {"max_utterance_ms": 250}, {"initial_timeout_ms": 32},
])
def test_config_validation(settings):
    with pytest.raises(ValueError):
        EndpointConfig(**settings)
