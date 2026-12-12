"""Deterministic transcription accuracy and timing metrics."""

import math
import unicodedata
from collections.abc import Sequence


def normalize_text(text: str) -> str:
    """Apply NFKC, case folding, punctuation removal, and whitespace collapse."""
    text = unicodedata.normalize("NFKC", text).casefold()
    text = "".join(char for char in text if not unicodedata.category(char).startswith("P"))
    return " ".join(text.split())


def _error_rate(reference: Sequence[str], prediction: Sequence[str]) -> float | None:
    if not reference:
        return None if prediction else 0.0
    row = list(range(len(prediction) + 1))
    for index, expected in enumerate(reference, start=1):
        next_row = [index]
        for offset, observed in enumerate(prediction, start=1):
            next_row.append(min(
                next_row[-1] + 1, row[offset] + 1, row[offset - 1] + (expected != observed)
            ))
        row = next_row
    return row[-1] / len(reference)


def word_error_rate(reference: str, prediction: str) -> float | None:
    """Return word edits per reference word."""
    return _error_rate(normalize_text(reference).split(), normalize_text(prediction).split())


def character_error_rate(reference: str, prediction: str) -> float | None:
    """Return code point edits per reference code point, including normalized spaces."""
    return _error_rate(normalize_text(reference), normalize_text(prediction))


def real_time_factor(processing_seconds: float, audio_seconds: float) -> float:
    """Return processing seconds per second of audio."""
    if not math.isfinite(processing_seconds) or processing_seconds < 0:
        raise ValueError("Processing time must be finite and nonnegative.")
    if not math.isfinite(audio_seconds) or audio_seconds <= 0:
        raise ValueError("Audio duration must be finite and positive.")
    return processing_seconds / audio_seconds
