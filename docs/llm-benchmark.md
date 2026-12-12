# Local LLM feasibility benchmark

The 2026-12-10 run compared streaming chat latency and objective task correctness for Llama 3.2 and Qwen 2.5 on the EchoThread development Mac.

## Environment and configuration

Apple MacBook Pro M1, arm64, 8 logical CPUs, 16 GB unified memory, macOS 26.5.2, Python 3.12.14, and Ollama server 0.32.15. Ollama reported these installed model details:

| Execution order | Installed tag | Model family and reported parameters | Format and quantization | Model size on disk |
| --- | --- | --- | --- | ---: |
| 1 | `llama3.2:latest` | llama, 3.2B | GGUF, Q4_K_M | 2,019,393,189 bytes |
| 2 | `qwen2.5:7b` | qwen2, 7.6B | GGUF, Q4_K_M | 4,683,087,332 bytes |

- Llama digest `a80c4f17acd55265feec403c7aef86be0c25983ab279d83f3bcd3abbcb5b8b72`
- Qwen digest `845dbda0ea48ed749caafd9e6037047aa19acfcfd82e704d7ca97d631a0b697e`

The [customer-support dataset](../benchmarks/customer_support_v1.json) is version 1. The retained report’s SHA-256 matches the dataset on disk: `7b6c20e0adb6ed23ed40af5333efb6502f99aa6a69dd37e995ca225663abd6cc`.

Each model received the same eight cases in the same order, repeated three times. The benchmark used streaming through `http://127.0.0.1:11434`, temperature 0.0, a 4,096-token context, a 128-token output limit, a 120-second socket inactivity timeout, and a five-minute keep-alive. Structured scenarios supplied their JSON schemas to Ollama.

## Latency and throughput

Statistics were recomputed from individual attempts. TTFT measures monotonic client time from request start to the first visible, non-whitespace text chunk. Complete response latency ends at the final completion record. Generation throughput is the mean of each attempt’s server-reported generated token count divided by its generation duration. Percentiles use nearest rank.

| Model | Call group | Attempts | TTFT mean / median / p95 | Complete mean / median / p95 | Throughput mean / median / p95 |
| --- | --- | ---: | ---: | ---: | ---: |
| Llama | First observed | 1 | 3,106.05 ms | 3,726.78 ms | 24.09 tok/s |
| Llama | Subsequent | 23 | 203.24 / 152.61 / 329.07 ms | 851.55 / 821.12 / 1,333.47 ms | 27.02 / 27.78 / 30.15 tok/s |
| Qwen | First observed | 1 | 5,186.09 ms | 5,901.36 ms | 13.76 tok/s |
| Qwen | Subsequent | 23 | 460.03 / 487.82 / 733.33 ms | 2,456.28 / 2,564.87 / 4,667.78 ms | 12.74 / 12.55 / 13.89 tok/s |

Each first-observed row contains a single measurement per metric. Ollama reported first-call load durations of 2,625.45 ms for Llama and 4,218.39 ms for Qwen, compared with subsequent mean load durations of 1.27 ms and 3.41 ms. These are server timings. Model residency was uncontrolled, and “subsequent” refers to execution order.

## Execution and objective evaluation

A successful inference returned a complete response with visible text. Structured correctness was recomputed by parsing the response, validating it against the case schema, and comparing expected fields. Open-ended replies were reviewed qualitatively.

| Metric | Llama | Qwen |
| --- | ---: | ---: |
| Successful inference | 24/24 (100%) | 24/24 (100%) |
| Failed inference | 0 | 0 |
| Valid JSON on structured cases | 12/12 (100%) | 12/12 (100%) |
| Schema-valid structured responses | 12/12 (100%) | 12/12 (100%) |
| Objectively correct | 6/12 (50%) | 9/12 (75%) |
| Open-ended attempts | 12 | 12 |

| Scenario | Evaluation | Llama | Qwen |
| --- | --- | ---: | ---: |
| Greeting | Manual | 3 replies | 3 replies |
| Order status | Manual | 3 replies | 3 replies |
| Duplicate charge | Manual | 3 replies | 3 replies |
| Refund request | Manual | 3 replies | 3 replies |
| Multi-turn order recall | Correct order ID | 3/3 | 3/3 |
| Unfamiliar charge | Correct billing intent | 0/3 | 3/3 |
| Receipt extraction | Correct order ID, item, and quantity | 3/3 | 3/3 |
| Balance calculation | All three amounts correct | 0/3 | 0/3 |

Llama classified the unfamiliar charge as `order_status` on all three attempts. The expected label was `billing`. For the arithmetic scenario, the expected subtotal, total, and balance were 2,400, 2,600, and 1,600 cents. Llama returned 1,200, 1,200, and 200. Qwen returned 2,400, 2,400, and 1,400. Both outputs passed schema validation and failed the expected-value check.

### Conversational review

Both models greeted the customer briefly. Llama acknowledged the order-status information gap, although opening with “No” could be heard as a shipping-status answer. Qwen asked for the order number despite the prompt already supplying it. On the duplicate charge, Qwen gave concrete checks for dates, items, and descriptions. Llama gave a shorter, more generic answer. Neither claimed to have issued a refund. Qwen’s offer to check order details and Llama’s conditional language about issuing a refund could imply capabilities unavailable in this milestone. These are subjective observations from the benchmark replies.

## Provisional architecture decision

Use Llama for latency-sensitive conversation provisionally. Keep Qwen as a candidate for complex structured tasks. Its objective advantage here came from one unique intent-classification scenario, and both models failed the arithmetic case. Use deterministic business tools for financial calculations when that layer is built. Model routing requires independent validation on held-out requests and remains unimplemented.

## Sequential component estimates

These estimates sum means from the retained, independently measured [STT](stt-benchmark.md), LLM, and [TTS](tts-benchmark.md) reports. They use warm STT and TTS and **subsequent complete-response** LLM latency, assuming the full reply is generated before synthesis starts.

| Model | STT mean | LLM mean | TTS mean | Estimated sequential sum |
| --- | ---: | ---: | ---: | ---: |
| Llama | 207.65 ms | 851.55 ms | 595.52 ms | 1,654.72 ms |
| Qwen | 207.65 ms | 2,456.28 ms | 595.52 ms | 3,259.45 ms |

Sums use unrounded values. End-to-end voice latency remains unmeasured. The estimates exclude capture, endpointing, pipeline coordination, playback, and contention between components. The TTS clips were benchmarked independently of the LLM outputs.

## Limitations

The dataset contains eight synthetic scenarios, only four of which are objectively scored. Repeats measure consistency and timing variability. They add no independent test cases. Conversational review is subjective. Ollama residency and caching were uncontrolled, and model order was fixed. Peak memory and simultaneous model residency remain unverified. The benchmark exercised no tool calls or agentic planning, and no end-to-end voice latency was measured.

## Reproduce

Use the installed models with the digests above, the same dataset and software versions, and a fresh report filename. For local server setup, see the [LLM guide](llm.md).

```sh
curl --noproxy '*' -fsS http://127.0.0.1:11434/api/version
OLLAMA_HOST=127.0.0.1:11434 ollama list
shasum -a 256 benchmarks/customer_support_v1.json

.venv/bin/python scripts/benchmark_llm.py \
  --models llama3.2:latest qwen2.5:7b \
  --dataset benchmarks/customer_support_v1.json \
  --repeat 3 --temperature 0 --max-output-tokens 128 --context-length 4096 \
  --timeout 120 --keep-alive 5m --output benchmark-results/ollama-reproduction.json
```
