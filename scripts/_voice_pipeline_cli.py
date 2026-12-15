"""Shared CLI wiring for the local file-to-file voice pipeline."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from echothread.llm import LLMError
from echothread.llm.ollama import DEFAULT_ENDPOINT, OllamaProvider
from echothread.stt.mlx_whisper import DEFAULT_LANGUAGE, MLXWhisperRecognizer
from echothread.tts.kokoro import DEFAULT_MODEL as DEFAULT_TTS_MODEL
from echothread.tts.kokoro import DEFAULT_VOICE, KokoroSynthesizer
from echothread.voice_pipeline import (
    DEFAULT_LLM_MODEL, DEFAULT_SYSTEM_PROMPT, VoicePipeline, VoicePipelineError, VoiceRequest,
    VoiceResult,
)


def add_provider_options(parser: argparse.ArgumentParser, *, stream_option: bool = True) -> None:
    parser.add_argument("--stt-model", type=Path, default=Path("models/whisper-base-mlx"),
                        help="Downloaded MLX Whisper model directory")
    parser.add_argument("--stt-language", default=DEFAULT_LANGUAGE)
    parser.add_argument("--llm-model", default=DEFAULT_LLM_MODEL)
    parser.add_argument("--system-prompt", default=DEFAULT_SYSTEM_PROMPT)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--context-length", type=int, default=4096)
    parser.add_argument("--max-output-tokens", type=int, default=128)
    parser.add_argument("--keep-alive", default="5m")
    parser.add_argument("--timeout", type=float, default=120.0, help="LLM socket inactivity seconds")
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    if stream_option:
        parser.add_argument("--llm-stream", action=argparse.BooleanOptionalAction, default=True)
    else:
        parser.set_defaults(llm_stream=True)
    parser.add_argument("--tts-model", type=Path, default=DEFAULT_TTS_MODEL)
    parser.add_argument("--tts-voices", type=Path, help="Local Kokoro voice pack")
    parser.add_argument("--tts-voice", default=DEFAULT_VOICE)
    parser.add_argument("--tts-speed", type=float, default=1.0)
    parser.add_argument("--tts-language", default="en-us")


def build_ollama(model: str, endpoint: str, timeout: float) -> tuple[OllamaProvider, str, dict]:
    llm = OllamaProvider(endpoint, timeout)
    server_version = llm.server_version()
    installed = next((
        item for item in llm.model_inventory()
        if (item.get("model") or item.get("name")) == model
        and not item.get("remote_host") and not item.get("remote_model")
    ), None)
    if installed is None:
        raise LLMError(f"Model {model!r} is absent from Ollama's local inventory. Run ollama list.")
    return llm, server_version, installed


def build_providers(
    args: argparse.Namespace,
) -> tuple[MLXWhisperRecognizer, OllamaProvider, KokoroSynthesizer, dict]:
    model = args.stt_model.expanduser().resolve()
    if not (model / "config.json").is_file():
        raise ValueError(f"Supply a downloaded MLX Whisper model directory: {model}")
    llm, server_version, installed = build_ollama(args.llm_model, args.endpoint, args.timeout)
    tts = KokoroSynthesizer(args.tts_model, args.tts_voices)
    configuration = {
        key: getattr(args, key) for key in (
            "stt_language", "llm_model", "system_prompt", "temperature", "context_length",
            "max_output_tokens", "keep_alive", "timeout", "endpoint", "llm_stream",
            "tts_voice", "tts_speed", "tts_language",
        )
    }
    configuration.update(
        stt_model=str(model), tts_model=str(tts.model_path), tts_voices=str(tts.voices_path),
        llm_model_metadata=installed, ollama_server=server_version,
    )
    return MLXWhisperRecognizer(str(model), args.stt_language), llm, tts, configuration


def build_pipeline(args: argparse.Namespace) -> tuple[VoicePipeline, dict]:
    recognizer, llm, tts, configuration = build_providers(args)
    return VoicePipeline(recognizer, llm, tts), configuration


def run_attempt(
    pipeline: VoicePipeline, args: argparse.Namespace, input_wav: Path, output_wav: Path,
) -> VoiceResult:
    request = VoiceRequest(
        input_wav=input_wav, output_wav=output_wav, llm_model=args.llm_model,
        system_prompt=args.system_prompt, tts_voice=args.tts_voice, tts_speed=args.tts_speed,
        tts_language=args.tts_language, temperature=args.temperature, context_length=args.context_length,
        max_output_tokens=args.max_output_tokens, keep_alive=args.keep_alive, stream_llm=args.llm_stream,
    )
    try:
        return pipeline.run(request)
    except VoicePipelineError as exc:
        return exc.result


def serialize_result(result: VoiceResult) -> dict:
    data = asdict(result)
    data["input_wav"] = str(result.input_wav)
    data["output_wav"] = str(result.output_wav) if result.output_wav is not None else None
    data["output_wav_validated"] = result.output_audio is not None
    data["timings"].update(
        total_seconds=result.timings.total_seconds,
        unattributed_seconds=result.timings.unattributed_seconds,
    )
    if result.response is not None:
        data["response"]["time_to_first_text_seconds"] = result.response.time_to_first_text_seconds
        data["response"]["runtime"][
            "generation_tokens_per_second"
        ] = result.response.runtime.generation_tokens_per_second
    return data


def require_new_report(parser: argparse.ArgumentParser, path: Path | None) -> None:
    if path is not None and (path.exists() or path.is_symlink()):
        parser.error("JSON report must name a new file.")


def write_report(path: Path, report: dict) -> None:
    payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as destination:
        destination.write(payload)
