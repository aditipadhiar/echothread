import http.client
import io
import json
from unittest.mock import MagicMock, Mock

import pytest

from echothread.llm import ChatMessage, ChatRequest, LLMError
from echothread.llm.ollama import OllamaProvider


@pytest.fixture
def request_data() -> ChatRequest:
    return ChatRequest(
        "test:latest",
        (
            ChatMessage("system", "Use only supplied facts."),
            ChatMessage("user", "I need help."),
            ChatMessage("assistant", "What happened?"),
            ChatMessage("user", "Where is my order?"),
        ),
        temperature=0.2, context_length=2048, max_output_tokens=64,
        keep_alive="-1", output_format={"type": "object"},
    )


@pytest.fixture
def transport():
    response = MagicMock()
    response.__enter__.return_value = response
    response.status = 200
    connection = Mock()
    connection.getresponse.return_value = response
    return Mock(return_value=connection), connection, response


@pytest.mark.parametrize("kwargs", [
    {"model": ""}, {"model": "test model"}, {"messages": ()},
    {"messages": (ChatMessage("system", "prompt"),)}, {"temperature": float("nan")},
    {"temperature": -1}, {"context_length": False}, {"max_output_tokens": 0},
    {"keep_alive": "forever"}, {"keep_alive": True}, {"output_format": {}},
    {"output_format": {"default": float("nan")}},
])
def test_request_validation(kwargs: dict) -> None:
    defaults = {"model": "test", "messages": (ChatMessage("user", "Hello"),)}
    with pytest.raises(ValueError):
        ChatRequest(**(defaults | kwargs))


@pytest.mark.parametrize(("role", "text"), [("tool", "hi"), ("user", " \t"), ("user", None)])
def test_invalid_message(role, text) -> None:
    with pytest.raises(ValueError):
        ChatMessage(role, text)


@pytest.mark.parametrize(("endpoint", "timeout"), [
    ("http://example.com", 1), ("https://127.0.0.1", 1),
    ("http://127.0.0.1/api", 1), ("http://127.0.0.1:0", 1),
    ("http://localhost", 0), ("http://localhost", float("inf")),
])
def test_configuration_validation(endpoint: str, timeout: float) -> None:
    with pytest.raises(ValueError):
        OllamaProvider(endpoint, timeout)


def test_generate(request_data: ChatRequest, transport) -> None:
    factory, connection, response = transport
    response.read.return_value = b'{"message":{"content":"Hello"},"done":true,"done_reason":"stop"}'
    result = OllamaProvider(
        timeout=12, connection_factory=factory, clock=iter([2., 3.]).__next__
    ).generate(request_data)

    method, path, body, headers = connection.request.call_args.args
    assert (method, path, headers) == ("POST", "/api/chat", {"Content-Type": "application/json"})
    assert json.loads(body) == {
        "model": "test:latest",
        "messages": [{"role": m.role, "content": m.content} for m in request_data.messages],
        "stream": False,
        "options": {"temperature": 0.2, "num_ctx": 2048, "num_predict": 64},
        "keep_alive": -1, "format": {"type": "object"},
    }
    factory.assert_called_once_with("127.0.0.1", 11434, timeout=12)
    connection.close.assert_called_once()
    assert result.text == "Hello"
    assert result.completed and result.done_reason == "stop"
    assert result.response_duration_seconds == 1
    assert result.time_to_first_text_seconds is None
    assert result.runtime.total_duration_seconds is None
    assert result.runtime.generation_tokens_per_second is None


def test_stream_timing_and_metadata(request_data: ChatRequest, transport) -> None:
    factory, connection, response = transport
    response.__iter__.return_value = iter([
        b"",
        b'{"message":{"thinking":"hidden","content":""},"done":false}',
        b'{"message":{"content":" "},"done":false}',
        b'{"message":{"content":"Hello"},"done":false}',
        b'{"message":{"content":" world"},"done":false}',
        b'{"done":true,"done_reason":"length","total_duration":2000000000,'
        b'"load_duration":500000000,"prompt_eval_count":30,"prompt_eval_duration":250000000,'
        b'"eval_count":20,"eval_duration":1000000000}',
    ])
    emit = Mock()
    result = OllamaProvider(
        connection_factory=factory, clock=iter([10., 10.25, 12.5]).__next__
    ).stream(request_data, emit)
    assert json.loads(connection.request.call_args.args[2])["stream"] is True
    assert result.text == " Hello world"
    assert [call.args[0] for call in emit.call_args_list] == [" ", "Hello", " world"]
    assert result.request_started_monotonic == 10
    assert result.first_text_monotonic == 10.25
    assert result.time_to_first_text_seconds == 0.25
    assert result.response_duration_seconds == 2.5
    assert result.visible_chunk_count == 2
    assert result.completed and result.done_reason == "length"
    assert result.runtime.total_duration_seconds == 2
    assert result.runtime.load_duration_seconds == 0.5
    assert result.runtime.prompt_eval_count == 30
    assert result.runtime.prompt_eval_duration_seconds == 0.25
    assert result.runtime.eval_count == 20
    assert result.runtime.eval_duration_seconds == 1
    assert result.runtime.generation_tokens_per_second == 20
    connection.close.assert_called_once()


def test_empty_stream_chunks_and_optional_metrics(request_data: ChatRequest, transport) -> None:
    factory, _, response = transport
    response.__iter__.return_value = iter([
        b'{"message":{"thinking":"hidden"},"done":false}',
        b'{"message":{"content":""},"done":false}',
        b'{"done":true,"eval_count":true,"eval_duration":0}',
    ])
    emit = Mock()
    result = OllamaProvider(
        connection_factory=factory, clock=iter([1., 2.]).__next__
    ).stream(request_data, emit)
    emit.assert_not_called()
    assert result.completed
    assert result.text == ""
    assert result.visible_chunk_count == 0
    assert result.time_to_first_text_seconds is None
    assert result.runtime.eval_count is None
    assert result.runtime.eval_duration_seconds == 0
    assert result.runtime.generation_tokens_per_second is None


@pytest.mark.parametrize(("failure", "message"), [
    (None, "before the final done record"),
    (http.client.IncompleteRead(b""), "interrupted"),
    (TimeoutError(), "timed out"),
])
def test_interrupted_stream(request_data: ChatRequest, transport, failure, message) -> None:
    factory, connection, response = transport

    def records():
        yield b'{"message":{"content":"Partial"},"done":false}'
        if failure:
            raise failure

    response.__iter__.return_value = records()
    with pytest.raises(LLMError, match=message) as error:
        OllamaProvider(
            connection_factory=factory, clock=iter([1., 1.5, 2.]).__next__
        ).stream(request_data, lambda _: None)
    result = error.value.partial
    assert result is not None and not result.completed
    assert result.text == "Partial"
    assert result.time_to_first_text_seconds == 0.5
    assert result.response_duration_seconds == 1
    assert result.runtime.generation_tokens_per_second is None
    connection.close.assert_called_once()


def test_connection_failure(request_data: ChatRequest, transport) -> None:
    factory, connection, _ = transport
    connection.request.side_effect = ConnectionRefusedError("refused")
    with pytest.raises(LLMError, match="connection failed") as error:
        OllamaProvider(connection_factory=factory).generate(request_data)
    assert not error.value.partial.completed
    assert error.value.partial.time_to_first_text_seconds is None
    connection.close.assert_called_once()


@pytest.mark.parametrize(("status", "data", "message"), [
    (404, b'{"error":"model not found"}', "HTTP 404"),
    (200, b'broken', "malformed JSON"),
    (200, b'{"error":"model crashed"}', "model crashed"),
])
def test_ollama_error(request_data: ChatRequest, transport, status, data, message) -> None:
    factory, connection, response = transport
    response.status = status
    response.read.return_value = data
    with pytest.raises(LLMError, match=message):
        OllamaProvider(connection_factory=factory).generate(request_data)
    connection.close.assert_called_once()


def test_preflight_endpoints(transport) -> None:
    factory, connection, response = transport
    response.read.side_effect = [b'{"version":"0.32.15"}', b'{"models":[{"name":"test:latest"}]}']
    provider = OllamaProvider(connection_factory=factory)
    assert provider.server_version() == "0.32.15"
    assert provider.model_inventory() == [{"name": "test:latest"}]
    assert [call.args for call in connection.request.call_args_list] == [
        ("GET", "/api/version"), ("GET", "/api/tags"),
    ]


def test_http_response_reads_chunked_ndjson(request_data: ChatRequest, transport) -> None:
    factory, connection, _ = transport
    # Split a JSON line across actual HTTP chunk frames.
    frames = [b'{"message":{"content":"Hi"}', b',"done":false}\n', b'{"done":true}\n']
    raw = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n"
    raw += b"".join(f"{len(frame):x}\r\n".encode() + frame + b"\r\n" for frame in frames)
    socket = Mock()
    socket.makefile.return_value = io.BufferedReader(io.BytesIO(raw + b"0\r\n\r\n"))
    response = http.client.HTTPResponse(socket)
    response.begin()
    connection.getresponse.return_value = response
    chunks: list[str] = []
    result = OllamaProvider(connection_factory=factory).stream(request_data, chunks.append)
    assert chunks == ["Hi"]
    assert result.completed and result.text == "Hi"
