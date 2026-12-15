"""Bounded, in-memory dialogue history."""

from collections import deque

from echothread.llm import ChatMessage


class ConversationHistory:
    def __init__(self, max_turns: int = 6) -> None:
        if type(max_turns) is not int or max_turns < 0:
            raise ValueError("History limit must be a nonnegative number of turns.")
        self._turns: deque[tuple[ChatMessage, ChatMessage]] = deque(maxlen=max_turns)

    def messages(self, system_prompt: str, transcript: str) -> tuple[ChatMessage, ...]:
        history = tuple(message for turn in self._turns for message in turn)
        return (ChatMessage("system", system_prompt), *history, ChatMessage("user", transcript))

    def remember(self, transcript: str, reply: str) -> None:
        self._turns.append((ChatMessage("user", transcript), ChatMessage("assistant", reply)))

    def reset(self) -> None:
        self._turns.clear()
