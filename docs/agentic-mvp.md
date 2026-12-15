# Tool-enabled voice assistant

EchoThread can use a local Ollama model to select read-only tools for fictional e-commerce support. The text CLI and optional voice mode share the same agent. The voice mode keeps the existing half-duplex chain from microphone and Silero endpoint detection through Whisper, Ollama, Kokoro, and speaker playback. The no-tools voice mode remains the default.

## Tool selection and grounding

The agent interprets the request and conversation context using Ollama's existing JSON Schema output. Native tool calling was not verified. The local model inventory probe was blocked by the sandbox, so use the already-installed model tags after verifying them in the regular Mac terminal. The user verified selected live requests. Neither model has been scored on the full tool-selection fixture set. [Live MVP validation](mvp-validation.md)

The planner returns an object containing `tool_calls`. Each call contains a registry `name` and an `arguments` object with one string `order_id`. The agent validates the entire plan before execution. Unknown names, extra fields, malformed or mismatched IDs, repeated calls, and plans exceeding three calls are rejected. It executes up to three distinct read-only tools in the selected order and stops on failure. There are no model-driven retries. Structured tool results feed a deterministic spoken renderer, which keeps replies short and prevents the model from inserting unsupported order facts, prices, or action claims. A request can ask for several checks in one turn.

| Tool | Arguments | Result for a known order |
| --- | --- | --- |
| `get_order_status` | `{ "order_id": "ET-1042" }` | Shipping or cancellation status |
| `check_refund_eligibility` | `{ "order_id": "ET-1042" }` | Eligibility boolean and reason |
| `get_billing_details` | `{ "order_id": "ET-1042" }` | Currency and settled charges in integer cents |

Tool results contain the canonical order ID, a `found` indicator, and the typed value if found. The refund check applies a fixed synthetic rule. An order must have a settled charge, a delayed or delivered status, and an open refund window. It performs no refund or mutation. The [version 1 store dataset](../src/echothread/business_tools/orders_v1.json) has six fictional orders covering delivered, in transit, delayed, cancelled, eligible, and ineligible cases. ET-1042 is delayed and refund-eligible, with two settled USD charges of $24.99. The [objective evaluation fixtures](../benchmarks/business_tool_selection_v1.json) define expected calls and exact arguments for seven requests. Mock-based checks exercise those contracts without measuring model accuracy.

## Identifier handling and privacy

The agent accepts the exact ET prefix and four digits while normalizing case and spacing. For example, `E T 1 0 4 2` becomes `ET-1042`. The transcript `81042` does not resolve to an order. Multiple different IDs, malformed IDs, or unknown orders ask the user to repeat the identifier. An explicit valid correction replaces the previous ID. An unresolved replacement clears it so a follow-up cannot silently operate on the prior order.

The active ID and conversation history are session-local. Text `/reset` clears both. Voice commits a confirmed ID and dialogue pair after completed playback. Diagnostics print the transcript, selected tool, validated synthetic ID, outcome, reply, and timings. They omit raw result payloads. Voice replies still contain the requested synthetic details. The microphone waveform is temporary and follows the existing cleanup behavior.

## Demo

In the Mac terminal, confirm the existing Ollama model and start the text assistant from the repository root:

```sh
OLLAMA_HOST=127.0.0.1:11434 ollama list
.venv/bin/python scripts/run_business_agent.py --llm-model llama3.2:latest --history-turns 6
```

Try “What is the status of order ET-1042?”, then “What charges are on that order, and is it eligible for a refund?” Try “Where is order 81042?” to confirm the assistant asks for the ID. Then correct it with “Actually, check ET-1043.” Use `/exit` to leave. To compare models, rerun with `--llm-model qwen2.5:7b` if installed.

With the existing voice models and microphone permission in place:

```sh
.venv/bin/python scripts/run_voice_assistant.py --business-tools \
  --llm-model llama3.2:latest --stt-model models/whisper-base-mlx \
  --tts-voice af_heart --history-turns 6 --max-turns 2
```

Wait for **Listening** before the order question and **Listening again** before the follow-up. Say “E T, one zero four two” as needed. Omitting `--business-tools` runs the existing conversational baseline. Text and voice work with the same tool planner. In voice tool mode, LLM timing measures structured plan completion, and first visible reply latency is unavailable because the spoken reply is generated from tool results. [Model setup and voice options](conversational-mvp.md)

## Prior live observations and remaining validation

The user reported two completed microphone-to-speaker turns in the earlier conversational baseline:

| Metric | Turn 1 | Turn 2 |
| --- | ---: | ---: |
| STT | 1,572 ms | 339 ms |
| LLM first text | 147 ms | 152 ms |
| LLM full | 2,301 ms | 2,323 ms |
| TTS | 4,885 ms | 3,799 ms |
| Processing | 9.176 s | 6.919 s |
| Playback | 14.950 s | 16.022 s |

The user reported that Whisper rendered ET-1042 as 81042 in turn 1 and correctly in turn 2. Baseline replies were too verbose. The later tool-enabled session demonstrated order-ID recall on a follow-up. The deterministic tests use mock providers. [Live MVP validation](mvp-validation.md) Real model tool-selection accuracy, acoustic playback onset, and real-time latency remain unmeasured. The demo uses fictional data, one order per turn, and no write operations, streaming synthesis, or full-duplex audio.
