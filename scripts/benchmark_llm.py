#!/usr/bin/env python3
"""Compare already-installed Ollama models on synthetic support conversations."""

import argparse
import hashlib
import json
import math
import os
import platform
import sys
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean, median

from echothread.evaluation.structured import Evaluation, check_schema, evaluate_response, parse_json
from echothread.llm import ChatMessage, ChatRequest, ChatResponse, LLMError, LLMProvider
from echothread.llm.ollama import DEFAULT_ENDPOINT, OllamaProvider

DEFAULT_DATASET = Path(__file__).resolve().parents[1] / "benchmarks" / "customer_support_v1.json"
DEFAULT_MODELS = ("llama3.2:latest", "qwen2.5:7b")


@dataclass(frozen=True, slots=True)
class Case:
    id: str
    category: str
    messages: tuple[ChatMessage, ...]
    schema: dict | None
    expected: dict | None


@dataclass(frozen=True, slots=True)
class Attempt:
    case_id: str
    repeat: int
    first_observed: bool
    response: ChatResponse | None
    evaluation: Evaluation | None = None
    error: str | None = None


def load_dataset(path: Path) -> tuple[list[Case], str]:
    content = path.read_bytes()
    data = parse_json(content.decode("utf-8"))
    if not isinstance(data, dict) or type(data.get("version")) is not int or data["version"] != 1:
        raise ValueError("Dataset must be a version 1 JSON object.")
    system = ChatMessage("system", data.get("system"))
    records = data.get("cases")
    if not isinstance(records, list) or not records:
        raise ValueError("Dataset must contain a nonempty cases array.")
    cases = []
    identifiers = set()
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Each dataset case must be an object.")
        identifier, category = record.get("id"), record.get("category")
        if not all(isinstance(value, str) and value.strip() for value in (identifier, category)):
            raise ValueError("Cases require a nonempty id and category.")
        if identifier in identifiers:
            raise ValueError(f"Duplicate case id: {identifier}")
        identifiers.add(identifier)
        messages = record.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError(f"{identifier}: messages must be a nonempty array.")
        turns = []
        for message in messages:
            if not isinstance(message, dict) or message.get("role") not in ("user", "assistant"):
                raise ValueError(f"{identifier}: each turn must have a user or assistant role.")
            turns.append(ChatMessage(message["role"], message.get("content")))
        if turns[-1].role != "user":
            raise ValueError(f"{identifier}: final message must have the user role.")
        schema = record.get("schema")
        expected = record.get("expected")
        if schema is not None:
            check_schema(schema)
        if expected is not None and (
            not isinstance(expected, dict) or not expected or schema is None or schema["type"] != "object"
        ):
            raise ValueError(f"{identifier}: expected fields require a nonempty object and object schema.")
        cases.append(Case(identifier, category, (system, *turns), schema, expected))
    return cases, hashlib.sha256(content).hexdigest()


def run_trials(
    provider: LLMProvider, cases: list[Case], requests: list[ChatRequest], repeats: int,
) -> list[Attempt]:
    attempts: list[Attempt] = []
    for repeat in range(1, repeats + 1):
        for case, request in zip(cases, requests, strict=True):
            first = not attempts
            try:
                response = provider.stream(request, lambda _: None)
            except LLMError as exc:
                attempts.append(Attempt(case.id, repeat, first, exc.partial, error=str(exc)))
                continue
            if not response.completed or not response.text.strip():
                attempts.append(Attempt(
                    case.id, repeat, first, response, error="No complete visible response."
                ))
                continue
            evaluation = evaluate_response(response.text, case.schema, case.expected)
            attempts.append(Attempt(case.id, repeat, first, response, evaluation))
    return attempts


def _statistics(values: list[float]) -> dict[str, float | int | None]:
    ordered = sorted(values)
    return {
        "count": len(ordered),
        "mean": mean(ordered) if ordered else None,
        "median": median(ordered) if ordered else None,
        "p95": ordered[math.ceil(0.95 * len(ordered)) - 1] if ordered else None,
    }


def _latency(responses: list[ChatResponse]) -> dict:
    return {
        "response_duration_seconds": _statistics([r.response_duration_seconds for r in responses]),
        "time_to_first_text_seconds": _statistics([
            value for r in responses if (value := r.time_to_first_text_seconds) is not None
        ]),
        "generation_tokens_per_second": _statistics([
            value for r in responses if (value := r.runtime.generation_tokens_per_second) is not None
        ]),
    }


def summarize(attempts: list[Attempt]) -> dict:
    first, subsequent, evaluations = [], [], []
    successful = 0
    for attempt in attempts:
        if attempt.error is not None or attempt.response is None:
            continue
        successful += 1
        (first if attempt.first_observed else subsequent).append(attempt.response)
        if attempt.evaluation is not None:
            evaluations.append(attempt.evaluation)
    return {
        "successful_attempts": successful,
        "failed_attempts": len(attempts) - successful,
        "first_observed": _latency(first),
        "subsequent": _latency(subsequent),
        "objective_evaluated": sum(e.objective_correct is not None for e in evaluations),
        "objective_correct": sum(e.objective_correct is True for e in evaluations),
        "schema_evaluated": sum(e.schema_valid is not None for e in evaluations),
        "schema_valid": sum(e.schema_valid is True for e in evaluations),
        "manual_review": sum(e.manual_review for e in evaluations),
    }


def _serialize_attempt(attempt: Attempt) -> dict:
    data = asdict(attempt)
    if attempt.response is not None:
        data["response"]["time_to_first_text_seconds"] = attempt.response.time_to_first_text_seconds
        data["response"]["runtime"][
            "generation_tokens_per_second"
        ] = attempt.response.runtime.generation_tokens_per_second
    return data


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-output-tokens", type=int, default=128)
    parser.add_argument("--context-length", type=int, default=4096)
    parser.add_argument("--timeout", type=float, default=120.0, help="Socket inactivity seconds")
    parser.add_argument("--keep-alive", default="5m")
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    parser.add_argument("--output", type=Path, help="Optional new JSON report file")
    args = parser.parse_args()

    if args.repeat < 1:
        parser.error("--repeat must be at least 1")
    if len(set(args.models)) != len(args.models):
        parser.error("--models must contain distinct identifiers")
    if args.output and (args.output.exists() or args.output.is_symlink()):
        parser.error("--output must name a new file")
    try:
        cases, digest = load_dataset(args.dataset)
        requests = [
            [
                ChatRequest(
                    model, case.messages, args.temperature, args.context_length,
                    args.max_output_tokens, args.keep_alive, output_format=case.schema,
                )
                for case in cases
            ]
            for model in args.models
        ]
        provider = OllamaProvider(args.endpoint, args.timeout)
        server_version = provider.server_version()
        inventory = {
            model.get("model") or model.get("name"): model for model in provider.model_inventory()
        }
    except (ValueError, OSError, LLMError) as exc:
        parser.error(str(exc))
    unavailable = [
        model for model in args.models
        if model not in inventory or inventory[model].get("remote_host")
        or inventory[model].get("remote_model")
    ]
    if unavailable:
        parser.error(f"Models absent from Ollama's local inventory: {', '.join(unavailable)}. Run ollama list.")

    started_at = datetime.now(UTC).isoformat()
    runs = []
    failures = 0
    for model, model_requests in zip(args.models, requests, strict=True):
        attempts = run_trials(provider, cases, model_requests, args.repeat)
        summary = summarize(attempts)
        failures += summary["failed_attempts"]
        runs.append({
            "model": model,
            "model_metadata": inventory[model],
            "summary": summary,
            "attempts": [_serialize_attempt(attempt) for attempt in attempts],
        })

    report = {
        "schema_version": 1,
        "started_at": started_at,
        "environment": {
            "system": platform.system(),
            "os_version": platform.mac_ver()[0] or platform.release(),
            "architecture": platform.machine(),
            "logical_cpu_count": os.cpu_count(),
            "python": platform.python_version(),
            "ollama_server": server_version,
        },
        "configuration": {
            "dataset": str(args.dataset.resolve()),
            "dataset_sha256": digest,
            "model_order": list(args.models),
            "repeat": args.repeat,
            "stream": True,
            "temperature": args.temperature,
            "context_length": args.context_length,
            "max_output_tokens": args.max_output_tokens,
            "socket_timeout_seconds": args.timeout,
            "keep_alive": args.keep_alive,
            "endpoint": args.endpoint,
        },
        "methodology": {
            "residency": "Uncontrolled; first-observed and subsequent calls may load or reuse a model.",
            "memory": "Process and peak unified memory were not measured.",
            "p95": "Nearest rank on successful observations with the metric available.",
        },
        "cases": [asdict(case) for case in cases],
        "runs": runs,
    }
    payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    try:
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as destination:
                destination.write(payload)
            print(f"Report: {args.output}")
        else:
            print(payload, end="")
    except OSError as exc:
        print(f"Could not write benchmark report: {exc}", file=sys.stderr)
        return 2
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
