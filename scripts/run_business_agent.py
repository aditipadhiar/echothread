#!/usr/bin/env python3
"""Test the local read-only business agent with typed input."""

import argparse
import sys

from _voice_pipeline_cli import build_ollama
from echothread.business_tools import BusinessTools
from echothread.conversation import ConversationHistory
from echothread.llm import ChatRequest, LLMError
from echothread.llm.ollama import DEFAULT_ENDPOINT
from echothread.orchestration.business_agent import BusinessAgent
from echothread.voice_pipeline import DEFAULT_LLM_MODEL, DEFAULT_SYSTEM_PROMPT


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llm-model", default=DEFAULT_LLM_MODEL)
    parser.add_argument("--history-turns", type=int, default=6)
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args()
    try:
        history = ConversationHistory(args.history_turns)
        llm, _, _ = build_ollama(args.llm_model, args.endpoint, args.timeout)
        agent = BusinessAgent(llm, BusinessTools())
        print("Synthetic store support. Use /reset or /exit.")
        while True:
            text = input("You: ").strip()
            if text == "/exit":
                return 0
            if text == "/reset":
                history.reset()
                agent.reset()
                print("Session reset.")
                continue
            if not text:
                continue
            try:
                reply = agent.respond(ChatRequest(
                    args.llm_model, history.messages(DEFAULT_SYSTEM_PROMPT, text),
                ))
            except LLMError as exc:
                print(f"Tool selection failed: {exc}", file=sys.stderr)
                continue
            print(f"Assistant: {reply.text}")
            if reply.llm_seconds is not None:
                print(f"LLM plan: {reply.llm_seconds * 1000:.0f} ms")
            history.remember(text, reply.text)
            agent.accept(reply)
    except (EOFError, KeyboardInterrupt):
        print("\nSession ended.")
        return 0
    except (OSError, ValueError, LLMError) as exc:
        print(f"Business agent stopped: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
