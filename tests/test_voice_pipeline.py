from dataclasses import replace
from itertools import count
from pathlib import Path
from unittest.mock import Mock

import pytest

from echothread.audio.wav import AudioMetadata, inspect_wav
from echothread.llm import ChatResponse, LLMError, RuntimeMetrics
from echothread.stt import TranscriptionResult
from echothread.tts import SynthesisResult
from echothread.voice_pipeline import Stage, VoicePipeline, VoicePipelineError, VoiceRequest


@pytest.fixture
def voice_providers() -> Mock:
    providers = Mock()
    providers.stt.transcribe.return_value = TranscriptionResult(
        " Where is my order? ", "fake-stt", "en", 1, 0.25, 0.25,
    )
    reply = ChatResponse(
        "fake-llm", " I can help. What is the order number? ", True, "stop",
        10, 10.125, 0.5, 3, RuntimeMetrics(load_duration_seconds=0.0625),
    )
    providers.llm.stream.return_value = reply
    providers.llm.generate.return_value = replace(reply, first_text_monotonic=None)
    providers.tts.synthesize.return_value = SynthesisResult(
        b"\x10\x00" * 12000, 24000, "fake-tts", "af_heart", 0.125,
    )
    return providers


def test_complete_pipeline_and_provider_reuse(wav_file: Path, voice_providers: Mock) -> None:
    pipeline = VoicePipeline(
        voice_providers.stt, voice_providers.llm, voice_providers.tts, clock=count().__next__,
    )
    output = wav_file.parent / "response.wav"
    request = VoiceRequest(
        wav_file, output, llm_model="qwen2.5:7b", system_prompt="Be brief.",
        tts_voice="am_adam", tts_speed=1.25,
    )
    result = pipeline.run(request)
    assert result.status == "success" and result.failure is None
    assert result.input_audio == AudioMetadata(1.0, 8000, 2)
    assert result.output_audio == inspect_wav(output) == AudioMetadata(0.5, 24000, 1)
    assert result.output_wav == output
    assert result.transcription.processing_seconds == 0.25
    assert result.response.time_to_first_text_seconds == 0.125
    assert result.synthesis.synthesis_seconds == 0.125
    assert result.synthesis.real_time_factor == 0.25
    assert list(result.timings.stage_seconds) == list(Stage)
    assert all(seconds == 1 for seconds in result.timings.stage_seconds.values())
    assert result.timings.total_seconds == 19
    assert result.timings.unattributed_seconds == 10
    assert [call[0] for call in voice_providers.mock_calls] == [
        "stt.transcribe", "llm.stream", "tts.synthesize",
    ]
    chat = voice_providers.llm.stream.call_args.args[0]
    assert chat.model == "qwen2.5:7b"
    assert [(msg.role, msg.content) for msg in chat.messages] == [
        ("system", "Be brief."), ("user", " Where is my order? "),
    ]
    spoken = voice_providers.tts.synthesize.call_args.args[0]
    assert spoken.text == " I can help. What is the order number? "
    assert spoken.voice == "am_adam" and spoken.speed == 1.25

    second = pipeline.run(replace(request, output_wav=output.with_stem("second"), stream_llm=False))
    assert second.status == "success"
    assert second.response.time_to_first_text_seconds is None
    assert voice_providers.stt.transcribe.call_count == 2
    assert voice_providers.llm.generate.call_count == 1
    assert voice_providers.tts.synthesize.call_count == 2


@pytest.mark.parametrize(("case", "stage", "calls"), [
    ("bad_input", Stage.INPUT_VALIDATION, []),
    ("stt_error", Stage.STT, ["stt.transcribe"]),
    ("empty_transcript", Stage.TRANSCRIPT_VALIDATION, ["stt.transcribe"]),
    ("llm_error", Stage.LLM, ["stt.transcribe", "llm.stream"]),
    ("empty_response", Stage.RESPONSE_VALIDATION, ["stt.transcribe", "llm.stream"]),
    ("truncated_response", Stage.RESPONSE_VALIDATION, ["stt.transcribe", "llm.stream"]),
    ("tts_error", Stage.TTS, ["stt.transcribe", "llm.stream", "tts.synthesize"]),
    ("write_error", Stage.WAV_WRITE, ["stt.transcribe", "llm.stream", "tts.synthesize"]),
    ("bad_output", Stage.OUTPUT_VALIDATION, ["stt.transcribe", "llm.stream", "tts.synthesize"]),
])
def test_failed_stage_stops_processing(
    case: str, stage: Stage, calls: list[str], wav_file: Path, voice_providers: Mock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = wav_file.parent / "response.wav"
    if case == "bad_input":
        wav_file.write_bytes(b"invalid wav")
    if case == "stt_error":
        voice_providers.stt.transcribe.side_effect = RuntimeError("STT unavailable")
    if case == "empty_transcript":
        voice_providers.stt.transcribe.return_value = replace(
            voice_providers.stt.transcribe.return_value, text="  ",
        )
    if case == "llm_error":
        voice_providers.llm.stream.side_effect = LLMError(
            "interrupted", partial=replace(voice_providers.llm.stream.return_value, completed=False),
        )
    if case in ("empty_response", "truncated_response"):
        reply = voice_providers.llm.stream.return_value
        voice_providers.llm.stream.return_value = (
            replace(reply, text=" ") if case == "empty_response"
            else replace(reply, done_reason="length")
        )
    if case == "tts_error":
        voice_providers.tts.synthesize.side_effect = RuntimeError("TTS unavailable")
    if case == "write_error":
        def broken_writer(_audio, path):
            path.write_bytes(b"partial")
            raise OSError("disk fault")

        monkeypatch.setattr(SynthesisResult, "write_wav", broken_writer)
    if case == "bad_output":
        monkeypatch.setattr(SynthesisResult, "write_wav", lambda _audio, path: path.write_bytes(b"bad"))
    pipeline = VoicePipeline(voice_providers.stt, voice_providers.llm, voice_providers.tts)
    with pytest.raises(VoicePipelineError) as exc:
        pipeline.run(VoiceRequest(wav_file, output))
    result = exc.value.result
    assert exc.value.stage is stage
    assert result.status == "failure"
    assert result.failure.stage is stage and result.failure.reason
    assert result.output_wav is None and not output.exists()
    assert not list(output.parent.glob(".voice-*"))
    assert [call[0] for call in voice_providers.mock_calls] == calls
    assert list(result.timings.stage_seconds)[-1] == stage
    if case == "llm_error":
        assert not result.response.completed and result.response.text


def test_existing_output_and_source_are_never_overwritten(wav_file: Path, voice_providers: Mock) -> None:
    original = wav_file.read_bytes()
    pipeline = VoicePipeline(voice_providers.stt, voice_providers.llm, voice_providers.tts)
    with pytest.raises(VoicePipelineError) as exc:
        pipeline.run(VoiceRequest(wav_file, wav_file))
    assert exc.value.stage is Stage.OUTPUT_PUBLISH
    assert wav_file.read_bytes() == original
