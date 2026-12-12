# Local language model

Phase 1.6 adds a typed chat interface, a loopback Ollama provider, and a benchmark for Llama 3.2 and Qwen 2.5. Chat history is supplied with each request as system, user, and assistant messages. The provider does not keep a conversation store. It supports a complete JSON response or newline-delimited streaming, including Ollama’s JSON mode and schema-constrained output. [Ollama chat API](https://docs.ollama.com/api/chat) · [Structured output](https://docs.ollama.com/capabilities/structured-outputs)

## Backend choice

| Approach | Fit for Phase 1.6 |
| --- | --- |
| Official Ollama Python SDK | Supports Python 3.12, typed responses, streaming, structured output, and HTTPX timeout configuration. It adds Ollama, HTTPX, and Pydantic to a project whose STT and TTS modules do not require them. |
| Direct Ollama HTTP | Supports the same chat modes and runtime metadata with Python 3.12’s `http.client` and `json`. EchoThread handles NDJSON framing, status errors, timeout translation, and partial-response reporting. |

EchoThread uses direct HTTP because it needs a small set of Ollama endpoints and can keep the provider dependency-free. The injectable connection factory and monotonic clock make error and timing tests deterministic. The provider opens connections on explicit calls. Package import does not start Ollama, load models, or send requests. [SDK dependency metadata](https://github.com/ollama/ollama-python/blob/main/pyproject.toml) · [Ollama streaming protocol](https://docs.ollama.com/api/streaming)

## Setup on macOS

Use the existing Python 3.12 virtual environment. Phase 1.6 adds no Python package dependencies. If the editable installation needs refreshing, run `.venv/bin/python -m pip install -e '.[dev]'` from the repository root.

If Ollama is already running locally with cloud disabled, reuse it. Otherwise quit the Ollama app or existing server and run this in a separate Mac terminal:

```sh
OLLAMA_HOST=127.0.0.1:11434 OLLAMA_NO_CLOUD=1 ollama serve
```

Verify the server and both installed models before running the benchmark:

```sh
curl --noproxy '*' -fsS http://127.0.0.1:11434/api/version
ollama list
```

The LLM adapter accepts loopback HTTP origins, defaulting to `http://127.0.0.1:11434`. The CLI checks the server version and installed model inventory before inference. Both `llama3.2:latest` and `qwen2.5:7b` must appear for the default comparison. If either is missing, leave that model out of the live run until it is available. The benchmark does not start the daemon or download models. [Ollama local configuration](https://docs.ollama.com/faq) · [Installed model list](https://docs.ollama.com/api/tags)

## Generation and timing

Use `OllamaProvider.generate(request)` for a complete response or `OllamaProvider.stream(request, on_text)` for synchronous text callbacks and a final result. Pass `output_format="json"` for JSON mode or a schema object for schema-constrained output. The benchmark additionally validates the generated text locally.

- **Request start and first text** use the same monotonic clock. The request starts after payload serialization, immediately before HTTP connection setup. The first-text time is recorded when a parsed `message.content` chunk contains a non-whitespace character, before invoking the callback. Empty or whitespace-only content, metadata, and `message.thinking` do not start the timer. Non-streaming responses have no first-text measurement.
- **TTFT** means elapsed time to first visible generated text in this project. A chunk may contain part of one token or multiple tokens. The visible chunk counter counts content chunks containing non-whitespace text. It is independent of Ollama’s tokenizer count.
- **Client response duration** ends at the processed final `done: true` record or when a failure is detected. This includes transport, parsing, and any synchronous callback delays. The benchmark callback does no work. Evaluation and report writing occur outside the timer.
- **Completion** requires a final `done: true` record. Premature EOF, malformed messages, HTTP errors, and socket timeouts raise `LLMError`. Chat request errors retain partial text and observed timing when available. The timeout applies to socket inactivity. It is not an overall generation deadline. A reported `done_reason` of `length` identifies a token-limit stop separately from a transport interruption.
- **Server runtime** records `total_duration`, `load_duration`, `prompt_eval_duration`, and `eval_duration` in seconds after dividing Ollama’s nanosecond values by one billion. It also records `prompt_eval_count` and `eval_count`. Generation throughput is `eval_count / eval_duration_seconds` when both are present and the duration is positive. Missing values are JSON null. [Ollama metric definitions](https://docs.ollama.com/api/chat)

## Benchmark and evaluation

The versioned [customer-support dataset](../benchmarks/customer_support_v1.json) has eight fictional scenarios. Four open-ended cases cover greeting, order status, billing, and refund support. Four objective cases cover multi-turn context, intent classification, extraction, and arithmetic reasoning. All cases use the same system instruction to avoid inventing details or claiming actions were taken. No business tools are connected.

The CLI runs each model’s complete case sequence before beginning the next model. Each model receives equivalent messages, schemas, and generation settings. The report records model order, installed metadata such as digest and quantization when available, the dataset hash, configuration, prompts, responses, and per-attempt timings.

The first attempted call for each model is reported separately from subsequent calls. Residency and cache state are uncontrolled, so either group can include model loads. Consult each attempt’s server-reported load time and completion status. Mean, median, and nearest-rank p95 use successful observations with that metric available. The first-observed group has at most one data point per model. Failures retain partial timings in the attempt record. Peak memory and per-process unified memory are not measured. Model file size in the inventory is not a memory measurement.

Inference succeeds when a completed response contains visible text. JSON parsing, schema validation, and objective correctness are reported separately. A response can succeed at inference while failing evaluation. The evaluator checks strict JSON and a defined schema subset covering single types, enums, object properties, required fields, boolean `additionalProperties`, and array `items`. It then compares explicit expected fields. Invalid JSON, schema violations, and wrong fields fail objective tasks. Unsupported schema keywords are rejected during dataset loading. Open-ended responses are flagged for manual review without exact-wording checks or a model judge.

To supply a custom dataset, pass `--dataset` with a UTF-8 JSON document using the same format. A version 1 dataset has a shared `system` string and a `cases` array. Each case has a unique `id`, a `category`, and user or assistant `messages` ending in a user turn. Optional `schema` enables structured validation. An `expected` object adds objective checks for the named fields.

```sh
.venv/bin/python scripts/benchmark_llm.py \
  --models llama3.2:latest qwen2.5:7b \
  --dataset benchmarks/customer_support_v1.json \
  --repeat 3 --temperature 0 --max-output-tokens 128 --context-length 4096 \
  --timeout 120 --keep-alive 5m --output benchmark-results/ollama-comparison.json
```

Omit `--output` for JSON on stdout. Use a fresh filename for each export. Any inference failure yields exit status 1 and remains in the report. Incorrect answers are recorded separately. Keep raw reports under the Git-ignored `benchmark-results/` directory.

## Validation and limitations

```sh
.venv/bin/python -m pytest --ignore=tests/integration
ECHOTHREAD_TEST_OLLAMA_MODEL=llama3.2:latest \
  .venv/bin/python -m pytest tests/integration/test_ollama.py
```

The real-model smoke test opts in with an already-installed local model. Deterministic tests mock the transport and exercise HTTP framing without a socket. The retained M1 run verified Ollama server 0.32.15 and both local models, with 48 successful inference attempts. [Live comparison results](llm-benchmark.md)

The small synthetic dataset supports feasibility checks rather than production-quality estimates. Prompt caching, model residency, and model order can affect latency. Different chat templates, tokenizers, and constrained decoding can also affect comparisons. Repeat measurements with both model orders if evaluating order effects. LLM streaming here is text-only. End-to-end voice integration remains outside Phase 1.6.
