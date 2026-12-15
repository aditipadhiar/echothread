from itertools import count
from pathlib import Path
from unittest.mock import Mock

import pytest

from echothread.audio import AudioFrame, CaptureStats, PCM, PCMFormat, PlaybackResult
from echothread.audio.pcm import read_pcm_wav
from echothread.conversation import ConversationHistory
from echothread.llm import ChatResponse, RuntimeMetrics
from echothread.orchestration.voice_assistant import VoiceAssistant, VoiceAssistantError
from echothread.stt import TranscriptionResult
from echothread.tts import SynthesisResult
from echothread.vad import Detection
from echothread.vad.endpoint import EndpointConfig


@pytest.fixture
def setup_assistant():
    providers, notices, paths = Mock(), [], []
    format = PCMFormat(16000)
    providers.capture.stats = CaptureStats(4, 0, 0)

    def new_capture():
        providers.capture.read.side_effect = iter([
            AudioFrame(index, float(index), PCM(bytes(320 * 2), format))
            for index in range(4)
        ])
        return format

    providers.capture.start.side_effect = new_capture
    providers.vad.detect.side_effect = lambda w: Detection(
        w.sequence, w.start_seconds, w.end_seconds, float(w.sequence == 0), w.sequence == 0, 0,
    )
    texts = iter(["Where is order 42?", "What number did I give?"])

    def transcribe(path: Path):
        assert read_pcm_wav(path).frame_count == 1024
        paths.append(path)
        return TranscriptionResult(next(texts), "fake", "en", 0.064, 0.1, 1.5625)

    providers.stt.transcribe.side_effect = transcribe
    providers.llm.stream.return_value = ChatResponse(
        "fake", "I can help.", True, "stop", 10, 10.25, 0.5, 2, RuntimeMetrics(),
    )
    providers.tts.synthesize.return_value = SynthesisResult(bytes(2400), 24000, "fake", "voice", 0.2)
    providers.playback.wait.return_value = PlaybackResult(True, 0)
    history = ConversationHistory(1)
    assistant = VoiceAssistant(
        providers.capture, providers.vad, providers.stt, providers.llm, providers.tts, providers.playback,
        history=history, endpoint=EndpointConfig(
            onset_ms=32, pre_roll_ms=0, min_speech_ms=32, silence_ms=32,
        ), notify=notices.append, clock=count().__next__,
    )
    return assistant, providers, notices, paths


def test_multiple_turns_half_duplex_context_and_timing(setup_assistant) -> None:
    assistant, providers, notices, paths = setup_assistant
    assert assistant.run(2) == 2
    calls = [call[0] for call in providers.mock_calls if call[0] not in {
        "capture.read", "vad.detect", "vad.reset",
    }]
    assert calls == [
        "capture.start", "capture.stop", "stt.transcribe", "llm.stream", "tts.synthesize",
        "playback.start", "playback.wait", "playback.stop",
    ] * 2
    second = providers.llm.stream.call_args.args[0].messages
    assert [(m.role, m.content) for m in second[1:]] == [
        ("user", "Where is order 42?"), ("assistant", "I can help."),
        ("user", "What number did I give?"),
    ]
    assert len(assistant.history.messages("Prompt", "Next")) == 4
    assistant.history.reset()
    assert len(assistant.history.messages("Prompt", "Next")) == 2
    assert paths and all(not path.exists() for path in paths)
    assert providers.vad.reset.call_count == 2
    assert notices.count("Speech detected") == 2 and "Listening again" in notices
    timing = next(line for line in notices if line.startswith("Turn timing"))
    for item in ("utterance=0.064 s", "endpoint=32 ms", "STT=100 ms", "LLM first text=250 ms",
                 "LLM full=500 ms", "TTS=200 ms", "playback=1.000 s", "processing=1.000 s"):
        assert item in timing


@pytest.mark.parametrize(("provider", "method", "stage"), [
    ("stt", "transcribe", "STT"), ("llm", "stream", "LLM"), ("tts", "synthesize", "TTS"),
    ("playback", "wait", "playback"),
])
def test_provider_failure_stops_session(setup_assistant, provider, method, stage) -> None:
    assistant, providers, _, paths = setup_assistant
    getattr(getattr(providers, provider), method).side_effect = RuntimeError("test failure")
    with pytest.raises(VoiceAssistantError, match=stage):
        assistant.run(2)
    providers.capture.start.assert_called_once()
    providers.capture.stop.assert_called_once()
    assert len(assistant.history.messages("Prompt", "Next")) == 2
    assert all(not path.exists() for path in paths)
    if provider == "playback":
        providers.playback.stop.assert_called_once()
    else:
        providers.playback.start.assert_not_called()


def test_capture_loss_and_cancel_cleanup(setup_assistant) -> None:
    assistant, providers, _, _ = setup_assistant
    providers.capture.stats = CaptureStats(1, 0, 1)
    with pytest.raises(VoiceAssistantError, match="Capture lost audio"):
        assistant.run(1)
    providers.capture.stop.assert_called_once()
    providers.stt.transcribe.assert_not_called()
    providers.capture.stats = CaptureStats(0, 0, 0)
    providers.capture.start.side_effect = KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        assistant.run(1)
    assert providers.capture.stop.call_count == 2


def test_empty_transcript_retries_without_adding_history(setup_assistant) -> None:
    assistant, providers, notices, _ = setup_assistant
    providers.stt.transcribe.side_effect = [
        TranscriptionResult(" ", "fake", "en", 0.064, 0.1, 1.5625),
        TranscriptionResult("Hello", "fake", "en", 0.064, 0.1, 1.5625),
    ]
    assert assistant.run(1) == 1
    assert providers.capture.stop.call_count == 2
    providers.llm.stream.assert_called_once()
    assert len(providers.llm.stream.call_args.args[0].messages) == 2
    assert "No transcript. Try speaking again." in notices


def test_timeout_ends_session_without_downstream_calls(setup_assistant) -> None:
    assistant, providers, notices, _ = setup_assistant
    assistant.endpoint = EndpointConfig(onset_ms=32, initial_timeout_ms=64)
    providers.vad.detect.side_effect = lambda w: Detection(
        w.sequence, w.start_seconds, w.end_seconds, 0, False, 0,
    )
    assert assistant.run() == 0
    assert "Speech waiting timeout. Session ended." in notices
    providers.capture.stop.assert_called_once()
    providers.stt.transcribe.assert_not_called()


def test_ctrl_c_during_playback_closes_output(setup_assistant) -> None:
    assistant, providers, _, _ = setup_assistant
    providers.playback.wait.side_effect = KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        assistant.run(2)
    providers.playback.stop.assert_called_once()
    providers.capture.start.assert_called_once()
    providers.capture.stop.assert_called_once()


def test_tool_enabled_voice_uses_same_business_agent(setup_assistant) -> None:
    from dataclasses import replace

    from echothread.business_tools import BusinessTools
    from echothread.orchestration.business_agent import BusinessAgent

    assistant, providers, notices, _ = setup_assistant
    assistant.agent = BusinessAgent(providers.llm, BusinessTools(), notify=notices.append)
    providers.stt.transcribe.side_effect = [
        TranscriptionResult("Where is ET-1042?", "test", "en", 0.064, 0.1, 1.5625),
        TranscriptionResult("Am I eligible for a refund?", "test", "en", 0.064, 0.1, 1.5625),
    ]
    providers.llm.generate.side_effect = [
        replace(providers.llm.stream.return_value, text=(
            '{"tool_calls":[{"name":"get_order_status","arguments":{"order_id":"ET-1042"}}]}'
        )),
        replace(providers.llm.stream.return_value, text=(
            '{"tool_calls":[{"name":"check_refund_eligibility","arguments":{"order_id":"ET-1042"}}]}'
        )),
    ]
    assert assistant.run(2) == 2
    assert "delayed" in providers.tts.synthesize.call_args_list[0].args[0].text
    assert "qualifies for a refund" in providers.tts.synthesize.call_args.args[0].text
    assert providers.capture.stop.call_count == providers.playback.stop.call_count == 2
    assert assistant.agent.confirmed_order_id == "ET-1042"
    providers.llm.stream.assert_not_called()
    assert any("LLM first text=n/a" in message and "LLM plan=500 ms" in message for message in notices)
