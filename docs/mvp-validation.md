# Tool-enabled release validation

The tool-enabled assistant was functionally validated for the scenarios below on the Apple M1 development Mac. These are **user-reported live terminal observations**. No additional live tests were run during release preparation. The business data is fictional.

## Text agent

| Scenario | Observed outcome | LLM planning |
| --- | --- | ---: |
| Check ET-1042 status | `get_order_status` returned delayed | 7,075 ms |
| Ask about charges and refund eligibility on “that order” | Retained ET-1042, returned two settled $24.99 charges and refund eligibility. It also repeated order status. | 8,564 ms |
| Check order 81042 | Asked for clarification with no tool execution | — |
| Correct the identifier to ET-1042 | Accepted the explicit correction and executed all three read-only tools | 11,757 ms |

The follow-up demonstrates reuse of the verified order ID in this session. The malformed identifier was not silently mapped to ET-1042. The correction demonstrates recovery, but running all three checks exceeded what the correction itself explicitly requested. No refund was issued.

## Voice agent

The user completed two consecutive half-duplex turns and the session exited successfully. The first transcript asked for ET-1042 status, and `get_order_status` found it delayed. The second asked about charges and refund eligibility without repeating the ID. The agent retained ET-1042 and returned both requested facts. It also called `get_order_status` again unnecessarily.

| Observed metric | Turn 1 | Turn 2 |
| --- | ---: | ---: |
| Captured utterance | 5.472 s | 5.280 s |
| Endpoint confirmation | 800 ms | 800 ms |
| STT | 2,501 ms | 264 ms |
| LLM planning | 3,293 ms | 8,690 ms |
| TTS | 3,962 ms | 5,063 ms |
| Processing | 9.946 s | 14.491 s |
| Playback | 3.429 s | 9.715 s |

Endpoint confirmation is the audio-relative run of silence used by the detector. Processing runs from temporary WAV preparation through audio readiness and excludes playback. STT, planning, and TTS timings are nested within processing. Playback measures the output stream from start through drain and close. Time to first audible output was not measured.

Planning and synthesis were the largest observed processing stages across the two turns. Turn 2 had the longest planning time and synthesized a longer reply. The extra status lookup added unnecessary content. These observations do not isolate why latency changed or establish general tool-selection accuracy.

## Deterministic coverage and limits

All 206 deterministic tests passed. They cover identifier normalization and correction, malformed and unknown IDs, refund rules, tool schema validation, the three-call cap, duplicate rejection, grounded replies, history, and mocked multi-turn voice coordination. [Objective tool-selection fixtures](../benchmarks/business_tool_selection_v1.json)

The live demonstration covers a small number of requests and one confirmed order in the voice session. Broader model accuracy, microphone robustness, acoustic latency, and behavior under contention remain unmeasured. The assistant uses validated structured JSON plans and local read-only tools. Native function calling, business mutations, full-duplex audio, barge-in, and streaming speech synthesis are outside this release. [Architecture and demo commands](agentic-mvp.md)
