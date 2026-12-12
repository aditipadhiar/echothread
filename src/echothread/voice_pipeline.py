"""Sequential, provider-independent file-to-file voice processing."""

from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from typing import Literal

from echothread.audio.wav import AudioMetadata, inspect_wav
from echothread.llm import ChatMessage, ChatRequest, ChatResponse, LLMError, LLMProvider
from echothread.stt import SpeechRecognizer, TranscriptionResult
from echothread.tts import SpeechSynthesizer, SynthesisRequest

DEFAULT_LLM_MODEL = "llama3.2:latest"
DEFAULT_SYSTEM_PROMPT = (
    "You are a customer-support assistant speaking aloud. Be concise and natural. "
    "Use short sentences and avoid unnecessary markdown. Acknowledge missing information "
    "and ask a short follow-up question when needed. Use only facts provided by the customer. "
    "Never invent customer details, order details, or policies. You have no business tools. "
    "Never claim that you looked up or changed an order, issued a refund, or took any action."
)


class Stage(StrEnum):
    INPUT_VALIDATION = "input_validation"
    STT = "stt"
    TRANSCRIPT_VALIDATION = "transcript_validation"
    LLM = "llm"
    RESPONSE_VALIDATION = "response_validation"
    TTS = "tts"
    WAV_WRITE = "wav_write"
    OUTPUT_VALIDATION = "output_validation"
    OUTPUT_PUBLISH = "output_publish"


@dataclass(frozen=True, slots=True)
class VoiceRequest:
    input_wav: Path
    output_wav: Path
    llm_model: str = DEFAULT_LLM_MODEL
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    tts_voice: str = "af_heart"
    tts_speed: float = 1.0
    tts_language: str = "en-us"
    temperature: float = 0.0
    context_length: int = 4096
    max_output_tokens: int = 128
    keep_alive: int | str = "5m"
    stream_llm: bool = True


@dataclass(frozen=True, slots=True)
class PipelineTimings:
    started_monotonic: float
    finished_monotonic: float
    stage_seconds: dict[Stage, float]

    @property
    def total_seconds(self) -> float:
        return self.finished_monotonic - self.started_monotonic

    @property
    def unattributed_seconds(self) -> float:
        return self.total_seconds - sum(self.stage_seconds.values())


@dataclass(frozen=True, slots=True)
class SynthesisMetrics:
    model: str
    voice: str
    audio: AudioMetadata
    synthesis_seconds: float
    real_time_factor: float


@dataclass(frozen=True, slots=True)
class PipelineFailure:
    stage: Stage
    reason: str


@dataclass(frozen=True, slots=True)
class VoiceResult:
    status: Literal["success", "failure"]
    input_wav: Path
    output_wav: Path | None
    timings: PipelineTimings
    input_audio: AudioMetadata | None
    transcription: TranscriptionResult | None
    response: ChatResponse | None
    synthesis: SynthesisMetrics | None
    output_audio: AudioMetadata | None
    failure: PipelineFailure | None


class VoicePipelineError(RuntimeError):
    """A failed stage with the intermediate results and timings available so far."""

    def __init__(self, result: VoiceResult, failure: PipelineFailure) -> None:
        super().__init__(f"{failure.stage}: {failure.reason}")
        self.result = result
        self.stage = failure.stage


class VoicePipeline:
    def __init__(
        self,
        recognizer: SpeechRecognizer,
        llm: LLMProvider,
        synthesizer: SpeechSynthesizer,
        *,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        self.recognizer = recognizer
        self.llm = llm
        self.synthesizer = synthesizer
        self._clock = clock

    def run(self, request: VoiceRequest) -> VoiceResult:
        started = self._clock()
        elapsed: dict[Stage, float] = {}
        current = Stage.INPUT_VALIDATION
        input_audio = output_audio = None
        transcription = response = synthesis = None

        @contextmanager
        def measure(stage: Stage) -> Iterator[None]:
            nonlocal current
            current = stage
            before = self._clock()
            try:
                yield
            finally:
                elapsed[stage] = self._clock() - before

        def result(failure: PipelineFailure | None = None) -> VoiceResult:
            return VoiceResult(
                status="failure" if failure else "success",
                input_wav=request.input_wav,
                output_wav=None if failure else request.output_wav,
                timings=PipelineTimings(started, self._clock(), elapsed),
                input_audio=input_audio,
                transcription=transcription,
                response=response,
                synthesis=synthesis,
                output_audio=output_audio,
                failure=failure,
            )

        try:
            with measure(Stage.INPUT_VALIDATION):
                input_audio = inspect_wav(request.input_wav)
            with measure(Stage.STT):
                transcription = self.recognizer.transcribe(request.input_wav)
            with measure(Stage.TRANSCRIPT_VALIDATION):
                user_message = ChatMessage("user", transcription.text)
            with measure(Stage.LLM):
                chat = ChatRequest(
                    model=request.llm_model,
                    messages=(ChatMessage("system", request.system_prompt), user_message),
                    temperature=request.temperature,
                    context_length=request.context_length,
                    max_output_tokens=request.max_output_tokens,
                    keep_alive=request.keep_alive,
                )
                if request.stream_llm:
                    response = self.llm.stream(chat, lambda _: None)
                else:
                    response = self.llm.generate(chat)
            with measure(Stage.RESPONSE_VALIDATION):
                if not response.completed or response.done_reason == "length":
                    raise ValueError("LLM response is incomplete or reached the output token limit.")
                if not isinstance(response.text, str) or not response.text.strip():
                    raise ValueError("LLM produced no visible response text.")
            with measure(Stage.TTS):
                audio = self.synthesizer.synthesize(SynthesisRequest(
                    response.text, request.tts_voice, request.tts_speed, request.tts_language,
                ))
                synthesis = SynthesisMetrics(
                    audio.model, audio.voice,
                    AudioMetadata(audio.audio_duration_seconds, audio.sample_rate, audio.channels),
                    audio.synthesis_seconds, audio.real_time_factor,
                )
            with ExitStack() as cleanup:
                with measure(Stage.WAV_WRITE):
                    if request.output_wav.suffix.lower() != ".wav":
                        raise ValueError("Output path must end in .wav.")
                    directory = cleanup.enter_context(TemporaryDirectory(
                        prefix=".voice-", dir=request.output_wav.parent, ignore_cleanup_errors=True,
                    ))
                    staged_wav = Path(directory) / "response.wav"
                    audio.write_wav(staged_wav)
                with measure(Stage.OUTPUT_VALIDATION):
                    validated_audio = inspect_wav(staged_wav)
                    if validated_audio != synthesis.audio:
                        raise ValueError("Output WAV metadata differs from synthesis metadata.")
                    output_audio = validated_audio
                with measure(Stage.OUTPUT_PUBLISH):
                    request.output_wav.hardlink_to(staged_wav)
        except Exception as exc:
            if isinstance(exc, LLMError) and current == Stage.LLM:
                response = exc.partial
            failure = PipelineFailure(current, str(exc) or type(exc).__name__)
            raise VoicePipelineError(result(failure), failure) from exc
        return result()
