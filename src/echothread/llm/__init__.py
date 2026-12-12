"""Typed, backend-independent interfaces for local chat generation."""

import json
import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, Protocol

Role = Literal["system", "user", "assistant"]
OutputFormat = Literal["json"] | dict[str, object]


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: Role
    content: str

    def __post_init__(self) -> None:
        if self.role not in ("system", "user", "assistant"):
            raise ValueError("Message role must be system, user or assistant.")
        if not isinstance(self.content, str) or not self.content.strip():
            raise ValueError("Message content must be a nonempty string.")


@dataclass(frozen=True, slots=True)
class ChatRequest:
    model: str
    messages: tuple[ChatMessage, ...]
    temperature: float = 0.0
    context_length: int = 4096
    max_output_tokens: int = 128
    keep_alive: int | str = "5m"
    output_format: OutputFormat | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model or any(c.isspace() for c in self.model):
            raise ValueError("Model must be a nonempty identifier without whitespace.")
        if (
            not isinstance(self.messages, tuple)
            or not all(isinstance(msg, ChatMessage) for msg in self.messages)
            or not self.messages
            or self.messages[-1].role != "user"
        ):
            raise ValueError("Provide a tuple of chat messages ending with a user message.")
        if (
            type(self.temperature) not in (float, int)
            or not math.isfinite(self.temperature)
            or self.temperature < 0
        ):
            raise ValueError("Temperature must be finite and nonnegative.")
        for name, value in (
            ("Context length", self.context_length), ("Maximum output tokens", self.max_output_tokens)
        ):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")
        if not (
            type(self.keep_alive) is int
            or isinstance(self.keep_alive, str)
            and re.fullmatch(r"-?[0-9]+|(?:[0-9]+(?:\.[0-9]+)?(?:h|m|s|ms|us|ns))+", self.keep_alive)
        ):
            raise ValueError("Keep-alive must be seconds or a duration such as 5m.")
        if self.output_format is not None and self.output_format != "json":
            if not isinstance(self.output_format, dict) or not self.output_format:
                raise ValueError("Output format must be 'json' or a nonempty JSON schema object.")
            try:
                json.dumps(self.output_format, allow_nan=False)
            except (TypeError, ValueError) as exc:
                raise ValueError("Output schema must be JSON serializable.") from exc


@dataclass(frozen=True, slots=True)
class RuntimeMetrics:
    total_duration_seconds: float | None = None
    load_duration_seconds: float | None = None
    prompt_eval_count: int | None = None
    prompt_eval_duration_seconds: float | None = None
    eval_count: int | None = None
    eval_duration_seconds: float | None = None

    @property
    def generation_tokens_per_second(self) -> float | None:
        if self.eval_count is None or not self.eval_duration_seconds:
            return None
        return self.eval_count / self.eval_duration_seconds


@dataclass(frozen=True, slots=True)
class ChatResponse:
    model: str
    text: str
    completed: bool
    done_reason: str | None
    request_started_monotonic: float
    first_text_monotonic: float | None
    response_duration_seconds: float
    visible_chunk_count: int
    runtime: RuntimeMetrics

    @property
    def time_to_first_text_seconds(self) -> float | None:
        if self.first_text_monotonic is None:
            return None
        return self.first_text_monotonic - self.request_started_monotonic


class LLMError(RuntimeError):
    """Local generation or transport failure, with any received partial result."""

    def __init__(self, message: str, *, partial: ChatResponse | None = None) -> None:
        super().__init__(message)
        self.partial = partial


class LLMProvider(Protocol):
    def generate(self, request: ChatRequest) -> ChatResponse:
        """Return the complete result from a non-streaming request."""
        ...

    def stream(self, request: ChatRequest, on_text: Callable[[str], None]) -> ChatResponse:
        """Pass visible text deltas to a callback and return the final result."""
        ...
