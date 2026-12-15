#!/usr/bin/env python3
"""Run a local half-duplex voice assistant from a regular terminal."""

import argparse
import sys
from pathlib import Path

from _voice_pipeline_cli import add_provider_options, build_providers
from echothread.audio import AudioDeviceError, AudioError, CaptureConfig, PCMFormat
from echothread.audio.sounddevice_backend import (
    SoundDeviceBackend, SoundDeviceCapture, SoundDevicePlayback,
)
from echothread.business_tools import BusinessTools
from echothread.conversation import ConversationHistory
from echothread.llm import ChatRequest, LLMError
from echothread.orchestration.business_agent import BusinessAgent
from echothread.orchestration.voice_assistant import AssistantConfig, VoiceAssistant, VoiceAssistantError
from echothread.tts import SynthesisRequest
from echothread.vad import VADConfig, VADError
from echothread.vad.endpoint import EndpointConfig
from echothread.vad.silero import DEFAULT_MODEL, SAMPLE_RATE, SileroVAD


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_provider_options(parser, stream_option=False)
    parser.add_argument("--vad-model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--vad-threshold", type=float, default=0.5)
    parser.add_argument("--input-device", type=int)
    parser.add_argument("--output-device", type=int)
    parser.add_argument("--endpoint-silence-ms", type=int, default=800)
    parser.add_argument("--speech-onset-ms", type=int, default=96)
    parser.add_argument("--pre-roll-ms", type=int, default=300)
    parser.add_argument("--min-speech-ms", type=int, default=250)
    parser.add_argument("--max-utterance-ms", type=int, default=30000)
    parser.add_argument("--initial-timeout-ms", type=int, default=15000)
    parser.add_argument("--history-turns", type=int, default=6)
    parser.add_argument("--max-turns", type=int, help="Maximum completed turns; omit for no turn limit")
    parser.add_argument("--business-tools", action="store_true", help="Enable synthetic order tools")
    args = parser.parse_args()
    if args.max_turns is not None and args.max_turns <= 0:
        parser.error("--max-turns must be positive")
    try:
        endpoint = EndpointConfig(
            args.speech_onset_ms, args.pre_roll_ms, args.min_speech_ms,
            args.endpoint_silence_ms, args.max_utterance_ms, args.initial_timeout_ms,
        )
        history = ConversationHistory(args.history_turns)
        ChatRequest(
            args.llm_model, history.messages(args.system_prompt, "Setup validation."),
            args.temperature, args.context_length, args.max_output_tokens, args.keep_alive,
        )
        SynthesisRequest("Setup validation.", args.tts_voice, args.tts_speed, args.tts_language)
        if not 0.5 <= args.tts_speed <= 2.0:
            raise ValueError("Kokoro speed must be between 0.5 and 2.0.")
        vad = SileroVAD(args.vad_model, VADConfig(args.vad_threshold))
        stt, llm, tts, _ = build_providers(args)
        for path in (tts.model_path, tts.voices_path):
            if not path.is_file():
                raise FileNotFoundError(f"Missing Kokoro asset: {path}. See docs/tts.md.")
        vad.prepare()
        backend = SoundDeviceBackend()
        capture = SoundDeviceCapture(CaptureConfig(sample_rate=SAMPLE_RATE, device=args.input_device), backend)
        output = backend.select("output", args.output_device)
        try:
            backend.check("output", output, PCMFormat(24000))
            rate = 24000
        except AudioDeviceError:
            rate = backend.native_rate(output)
            backend.check("output", output, PCMFormat(rate))
            print(f"Converting 24 kHz Kokoro audio to {rate} Hz for playback.", flush=True)
        def notify(message: str) -> None:
            print(message, flush=True)

        agent = BusinessAgent(llm, BusinessTools(), notify=notify) if args.business_tools else None
        assistant = VoiceAssistant(
            capture, vad, stt, llm, tts, SoundDevicePlayback(backend), history=history,
            endpoint=endpoint, config=AssistantConfig(
                args.llm_model, args.system_prompt, args.tts_voice, args.tts_speed, args.tts_language,
                args.temperature, args.context_length, args.max_output_tokens, args.keep_alive,
                output.index, rate,
            ), notify=notify, agent=agent,
        )
        completed = assistant.run(args.max_turns)
        print(f"Session ended. Completed turns: {completed}.")
    except KeyboardInterrupt:
        print("\nSession interrupted.")
        return 130
    except (VoiceAssistantError, VADError, AudioError, LLMError, OSError, ValueError) as exc:
        print(f"Voice assistant stopped: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
