import pytest

from echothread.evaluation.metrics import character_error_rate, real_time_factor, word_error_rate


@pytest.mark.parametrize(("reference", "prediction", "wer", "cer"), [
    ("Full match", "Full match", 0.0, 0.0),
    (" ＳTRAẞE!\t now ", "strasse now", 0.0, 0.0),
    ("cat dog", "bat dog", 0.5, 1 / 7),
    ("cat", "cat dog", 1.0, 4 / 3),
    ("cat dog", "cat", 0.5, 4 / 7),
    ("cat", "", 1.0, 1.0),
    (" ", "!", 0.0, 0.0),
    ("", "text", None, None),
])
def test_error_rates(reference: str, prediction: str, wer: float | None, cer: float | None) -> None:
    assert word_error_rate(reference, prediction) == wer
    assert character_error_rate(reference, prediction) == cer


@pytest.mark.parametrize(("elapsed", "duration", "expected"), [(1.0, 4.0, 0.25), (0.0, 2.0, 0.0)])
def test_real_time_factor(elapsed: float, duration: float, expected: float) -> None:
    assert real_time_factor(elapsed, duration) == expected


@pytest.mark.parametrize(("elapsed", "duration"), [
    (-1.0, 2.0), (1.0, 0.0), (1.0, -1.0), (float("nan"), 1.0), (1.0, float("inf")),
])
def test_invalid_real_time_factor(elapsed: float, duration: float) -> None:
    with pytest.raises(ValueError):
        real_time_factor(elapsed, duration)
