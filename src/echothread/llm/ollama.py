"""Direct loopback HTTP adapter for Ollama's chat API."""

import http.client
import ipaddress
import json
import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict
from time import monotonic
from urllib.parse import urlsplit

from echothread.llm import ChatRequest, ChatResponse, LLMError, RuntimeMetrics

DEFAULT_ENDPOINT = "http://127.0.0.1:11434"


def _object(data: bytes) -> dict:
    try:
        value = json.loads(data)
    except (ValueError, UnicodeError) as exc:
        raise LLMError("Ollama returned malformed JSON.") from exc
    if not isinstance(value, dict):
        raise LLMError("Ollama returned a JSON value instead of an object.")
    if value.get("error"):
        raise LLMError(f"Ollama reported an error: {value['error']}")
    return value


def _metrics(record: dict) -> RuntimeMetrics:
    def count(key: str) -> int | None:
        value = record.get(key)
        return value if type(value) is int and value >= 0 else None

    def seconds(key: str) -> float | None:
        value = count(key)
        return value / 1_000_000_000 if value is not None else None

    return RuntimeMetrics(
        total_duration_seconds=seconds("total_duration"),
        load_duration_seconds=seconds("load_duration"),
        prompt_eval_count=count("prompt_eval_count"),
        prompt_eval_duration_seconds=seconds("prompt_eval_duration"),
        eval_count=count("eval_count"),
        eval_duration_seconds=seconds("eval_duration"),
    )


def _visible_text(record: dict) -> str:
    message = record.get("message", {})
    if not isinstance(message, dict) or not isinstance(message.get("content", ""), str):
        raise LLMError("Ollama returned an invalid chat message.")
    return message.get("content", "")


class OllamaProvider:
    def __init__(
        self,
        endpoint: str = DEFAULT_ENDPOINT,
        timeout: float = 120.0,
        *,
        connection_factory: Callable[..., http.client.HTTPConnection] = http.client.HTTPConnection,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        url = urlsplit(endpoint)
        host = url.hostname or ""
        try:
            loopback = ipaddress.ip_address(host).is_loopback
        except ValueError:
            loopback = host == "localhost"
        if (
            url.scheme != "http" or not loopback or url.username is not None
            or url.path not in ("", "/") or url.query or url.fragment
        ):
            raise ValueError("Ollama endpoint must be a loopback HTTP origin.")
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Timeout must be finite and positive.")
        self._host = host
        port = url.port
        if port == 0:
            raise ValueError("Ollama endpoint port must be positive.")
        self._port = 80 if port is None else port
        self._timeout = timeout
        self._connection_factory = connection_factory
        self._clock = clock

    @contextmanager
    def _open(
        self, path: str, payload: bytes | None = None
    ) -> Iterator[http.client.HTTPResponse]:
        try:
            connection = self._connection_factory(self._host, self._port, timeout=self._timeout)
            try:
                if payload is None:
                    connection.request("GET", path)
                else:
                    connection.request("POST", path, payload, {"Content-Type": "application/json"})
                with connection.getresponse() as response:
                    if response.status != 200:
                        body = response.read(4096).decode("utf-8", errors="replace").strip()
                        raise LLMError(f"Ollama HTTP {response.status} for {path}: {body}")
                    yield response
            finally:
                connection.close()
        except TimeoutError as exc:
            raise LLMError(f"Ollama timed out after {self._timeout:g}s of socket inactivity.") from exc
        except (OSError, http.client.HTTPException) as exc:
            raise LLMError(f"Ollama connection failed or was interrupted at {self._host}: {exc}") from exc

    def server_version(self) -> str:
        with self._open("/api/version") as response:
            version = _object(response.read()).get("version")
        if not isinstance(version, str) or not version:
            raise LLMError("Ollama did not report a server version.")
        return version

    def model_inventory(self) -> list[dict]:
        """Return installed model metadata without starting or loading a model."""
        with self._open("/api/tags") as response:
            models = _object(response.read()).get("models")
        if not isinstance(models, list) or not all(isinstance(model, dict) for model in models):
            raise LLMError("Ollama returned an invalid installed model list.")
        return models

    def generate(self, request: ChatRequest) -> ChatResponse:
        return self._chat(request, None)

    def stream(self, request: ChatRequest, on_text: Callable[[str], None]) -> ChatResponse:
        return self._chat(request, on_text)

    def _chat(
        self, request: ChatRequest, on_text: Callable[[str], None] | None
    ) -> ChatResponse:
        payload = {
            "model": request.model,
            "messages": [asdict(message) for message in request.messages],
            "stream": on_text is not None,
            "options": {
                "temperature": request.temperature,
                "num_ctx": request.context_length,
                "num_predict": request.max_output_tokens,
            },
            "keep_alive": (
                int(request.keep_alive)
                if isinstance(request.keep_alive, str) and request.keep_alive.lstrip("-").isdigit()
                else request.keep_alive
            ),
        }
        if request.output_format is not None:
            payload["format"] = request.output_format
        body = json.dumps(payload, allow_nan=False).encode()

        chunks: list[str] = []
        visible_chunks = 0
        first_text = None
        started = self._clock()
        try:
            with self._open("/api/chat", body) as response:
                records = response if on_text is not None else (response.read(),)
                for raw in records:
                    if not raw.strip():
                        continue
                    record = _object(raw)
                    text = _visible_text(record)
                    if text:
                        chunks.append(text)
                        if text.strip():
                            visible_chunks += 1
                            if first_text is None and on_text is not None:
                                first_text = self._clock()
                        if on_text is not None:
                            on_text(text)
                    if record.get("done") is True:
                        reason = record.get("done_reason")
                        return ChatResponse(
                            request.model, "".join(chunks), True,
                            reason if isinstance(reason, str) else None,
                            started, first_text, self._clock() - started,
                            visible_chunks, _metrics(record),
                        )
            raise LLMError("Ollama response ended before the final done record.")
        except LLMError as exc:
            partial = ChatResponse(
                request.model, "".join(chunks), False, None,
                started, first_text, self._clock() - started, visible_chunks, RuntimeMetrics(),
            )
            raise LLMError(str(exc), partial=partial) from exc
