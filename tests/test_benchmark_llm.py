import json
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from echothread.llm import ChatMessage, ChatRequest, ChatResponse, LLMError, RuntimeMetrics


@pytest.fixture
def benchmark(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import benchmark_llm

    return benchmark_llm


def response(text: str, duration: float, *, model: str = "local", completed: bool = True):
    return ChatResponse(
        model, text, completed, None, 0.0, 0.125, duration, 2,
        RuntimeMetrics(eval_count=12, eval_duration_seconds=0.5),
    )


def test_aggregation_separates_failed_attempts_and_wrong_answers(benchmark) -> None:
    messages = (ChatMessage("user", "Extract the count."),)
    case = benchmark.Case(
        "one", "extraction", messages,
        {"type": "object", "properties": {"count": {"type": "integer"}}, "required": ["count"]},
        {"count": 3},
    )
    provider = Mock()
    provider.stream.side_effect = [
        LLMError("interrupted", partial=response("partial", 8, completed=False)),
        response('{"count":2}', 4),
        response('{"count":3}', 2),
        response("not json", 3),
    ]
    attempts = benchmark.run_trials(provider, [case], [ChatRequest("local", messages)], 4)
    assert attempts[0].response.text == "partial"
    assert attempts[0].evaluation is None
    assert attempts[1].evaluation.mismatched_fields == ("count",)
    summary = benchmark.summarize(attempts)
    assert summary["successful_attempts"] == 3
    assert summary["failed_attempts"] == 1
    assert summary["objective_correct"] == 1
    assert summary["objective_evaluated"] == 3
    assert summary["schema_valid"] == 2
    assert summary["first_observed"]["response_duration_seconds"]["count"] == 0
    assert summary["subsequent"]["response_duration_seconds"] == {
        "count": 3, "mean": 3, "median": 3, "p95": 4,
    }
    assert summary["subsequent"]["time_to_first_text_seconds"]["mean"] == 0.125
    assert summary["subsequent"]["generation_tokens_per_second"]["mean"] == 24


def test_bundled_dataset_and_cli_report(
    benchmark, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    output = tmp_path / "results" / "comparison.json"
    cases, digest = benchmark.load_dataset(benchmark.DEFAULT_DATASET)
    assert len(cases) == 8 and len(digest) == 64
    assert sum(case.expected is not None for case in cases) == 4

    provider = Mock()
    provider.server_version.return_value = "0.32.15"
    provider.model_inventory.return_value = [
        {"name": "llama3.2:latest", "digest": "sample-digest"},
        {"model": "qwen2.5:7b", "size": 123},
    ]
    provider.stream.side_effect = lambda request, _: response("Hello", 0.5, model=request.model)
    monkeypatch.setattr(benchmark, "OllamaProvider", Mock(return_value=provider))
    monkeypatch.setattr(sys, "argv", [
        "benchmark_llm.py", "--repeat", "2", "--context-length", "2048",
        "--output", str(output), "--models", "qwen2.5:7b", "llama3.2:latest",
    ])
    assert benchmark.main() == 0
    report = json.loads(output.read_text())
    assert report["configuration"]["model_order"] == ["qwen2.5:7b", "llama3.2:latest"]
    assert report["configuration"]["dataset_sha256"] == digest
    assert report["runs"][1]["model_metadata"]["digest"] == "sample-digest"
    assert report["runs"][0]["summary"]["successful_attempts"] == 16
    assert report["runs"][0]["summary"]["manual_review"] == 8
    assert report["runs"][0]["summary"]["objective_correct"] == 0
    assert report["runs"][0]["attempts"][0]["response"]["time_to_first_text_seconds"] == 0.125
    sent = [call.args[0] for call in provider.stream.call_args_list]
    assert [request.model for request in sent] == ["qwen2.5:7b"] * 16 + ["llama3.2:latest"] * 16
    assert [request.messages for request in sent[:16]] == [request.messages for request in sent[16:]]
    assert all(request.context_length == 2048 for request in sent)


def test_preflight_stops_if_model_unavailable(benchmark, monkeypatch: pytest.MonkeyPatch) -> None:
    provider = Mock()
    provider.model_inventory.return_value = [
        {"name": "llama3.2:latest"}, {"name": "qwen2.5:7b", "remote_host": "example.invalid"},
    ]
    monkeypatch.setattr(benchmark, "OllamaProvider", Mock(return_value=provider))
    monkeypatch.setattr(sys, "argv", ["benchmark_llm.py"])
    with pytest.raises(SystemExit) as error:
        benchmark.main()
    assert error.value.code == 2
    provider.stream.assert_not_called()
