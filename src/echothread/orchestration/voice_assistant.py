"""Half-duplex orchestration of the existing local voice providers."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from echothread.audio import AudioCapture, AudioPlayback, PCM, PCMFormat
from echothread.audio.pcm import resample_pcm, write_pcm_wav
from echothread.conversation import ConversationHistory
from echothread.llm import ChatRequest, LLMProvider
from echothread.orchestration.business_agent import BusinessAgent
from echothread.stt import SpeechRecognizer
from echothread.tts import SpeechSynthesizer, SynthesisRequest
from echothread.vad import VADDiscontinuityError, VoiceActivityDetector
from echothread.vad.endpoint import EndpointConfig, EndpointDetector, EndpointState, Utterance
from echothread.vad.silero import SAMPLE_RATE, WINDOW_SAMPLES
from echothread.vad.windows import WindowAccumulator
from echothread.voice_pipeline import DEFAULT_LLM_MODEL, DEFAULT_SYSTEM_PROMPT


class VoiceAssistantError(RuntimeError):
    """The session stopped at a named stage."""

    def __init__(self, stage: str, reason: Exception) -> None:
        super().__init__(f"{stage}: {reason}")
        self.stage = stage


@dataclass(frozen=True, slots=True)
class AssistantConfig:
    model: str = DEFAULT_LLM_MODEL
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    voice: str = "af_heart"
    speed: float = 1.0
    language: str = "en-us"
    temperature: float = 0.0
    context_length: int = 4096
    max_output_tokens: int = 128
    keep_alive: int | str = "5m"
    output_device: int | None = None
    output_rate: int | None = None


@dataclass(frozen=True, slots=True)
class TurnMetrics:
    utterance_seconds: float
    endpoint_confirmation_seconds: float | None
    stt_seconds: float
    llm_first_text_seconds: float | None
    llm_response_seconds: float | None
    tts_seconds: float
    playback_seconds: float
    processing_seconds: float


class VoiceAssistant:
    def __init__(
        self, capture: AudioCapture, vad: VoiceActivityDetector, stt: SpeechRecognizer,
        llm: LLMProvider, tts: SpeechSynthesizer, playback: AudioPlayback, *,
        history: ConversationHistory, endpoint: EndpointConfig = EndpointConfig(),
        config: AssistantConfig = AssistantConfig(), notify: Callable[[str], None] = print,
        clock: Callable[[], float] = monotonic,
        agent: BusinessAgent | None = None,
    ) -> None:
        self.capture, self.vad, self.stt, self.llm, self.tts, self.playback = capture, vad, stt, llm, tts, playback
        self.history = history
        self.endpoint = endpoint
        self.config = config
        self.notify = notify
        self.clock = clock
        self.agent = agent

    def _check_capture_loss(self) -> None:
        stats = self.capture.stats
        if stats.dropped_blocks or stats.device_overflows:
            raise VADDiscontinuityError(
                f"Capture lost audio (queue drops={stats.dropped_blocks}, device overflows={stats.device_overflows})."
            )

    def _listen(self) -> Utterance | None:
        accumulator = WindowAccumulator(SAMPLE_RATE, WINDOW_SAMPLES)
        detector = EndpointDetector(self.endpoint)
        self.vad.reset()
        utterance = None
        trailing_samples = unused_windows = 0
        try:
            if self.capture.start() != accumulator.format:
                raise ValueError("Capture must supply 16 kHz mono PCM16.")
            last_frame = self.clock()
            while detector.state != EndpointState.TIMED_OUT and utterance is None:
                self._check_capture_loss()
                frame = self.capture.read()
                self._check_capture_loss()
                if frame is None:
                    if self.clock() - last_frame >= 3.0:
                        raise TimeoutError("No microphone frames received for 3 seconds.")
                    continue
                last_frame = self.clock()
                windows = accumulator.push(frame)
                for index, window in enumerate(windows):
                    was_waiting = detector.state == EndpointState.WAITING
                    utterance = detector.push(window, self.vad.detect(window))
                    if was_waiting and detector.state == EndpointState.ACTIVE:
                        self.notify("Speech detected")
                    if utterance is not None or detector.state == EndpointState.TIMED_OUT:
                        unused_windows = len(windows) - index - 1
                        break
        finally:
            try:
                self.capture.stop()
            finally:
                trailing_samples = accumulator.finish()
        self._check_capture_loss()
        if trailing_samples or unused_windows:
            self.notify(f"Outside turn boundary: {trailing_samples + unused_windows * WINDOW_SAMPLES} buffered samples.")
        return utterance

    def run(self, max_turns: int | None = None) -> int:
        if max_turns is not None and (type(max_turns) is not int or max_turns <= 0):
            raise ValueError("Maximum turns must be positive.")
        completed = 0
        listening_again = False
        try:
            while max_turns is None or completed < max_turns:
                self.notify("Listening again" if listening_again else "Listening")
                listening_again = True
                utterance = self._listen()
                if utterance is None:
                    self.notify("Speech waiting timeout. Session ended.")
                    break
                metric = self._respond(utterance)
                if metric is not None:
                    completed += 1
        except VoiceAssistantError:
            raise
        except Exception as exc:
            raise VoiceAssistantError("capture", exc) from exc
        return completed

    def _respond(self, utterance: Utterance) -> TurnMetrics | None:
        settings = self.config
        self.notify(f"Processing ({utterance.reason} endpoint)")
        started = self.clock()
        stage = "STT"
        try:
            with TemporaryDirectory(prefix="echothread-utterance-") as directory:
                wav = Path(directory) / "utterance.wav"
                write_pcm_wav(wav, utterance.pcm)
                transcript = self.stt.transcribe(wav)
            if not transcript.text.strip():
                self.notify("No transcript. Try speaking again.")
                return None
            self.notify(f"User: {transcript.text}")
            stage = "LLM"
            request = ChatRequest(
                settings.model, self.history.messages(settings.system_prompt, transcript.text),
                settings.temperature, settings.context_length, settings.max_output_tokens,
                settings.keep_alive,
            )
            agent_reply = None
            if self.agent is not None:
                stage = "business agent"
                agent_reply = self.agent.respond(request)
                reply, llm_seconds = agent_reply.text, agent_reply.llm_seconds
                llm_first_text = None
            else:
                response = self.llm.stream(request, lambda _: None)
                if not response.completed or response.done_reason == "length" or not response.text.strip():
                    raise ValueError("The language model returned a blank, incomplete, or truncated reply.")
                reply, llm_seconds = response.text, response.response_duration_seconds
                llm_first_text = response.time_to_first_text_seconds
            self.notify(f"Assistant: {reply}")
            stage = "TTS"
            audio = self.tts.synthesize(SynthesisRequest(
                reply, settings.voice, settings.speed, settings.language,
            ))
            pcm = PCM(audio.pcm16, PCMFormat(audio.sample_rate))
            if settings.output_rate is not None:
                pcm = resample_pcm(pcm, settings.output_rate)
            processing = self.clock() - started
            stage = "playback"
            self.notify("Speaking")
            playback_start = self.clock()
            try:
                self.playback.start(pcm, device=settings.output_device)
                result = self.playback.wait()
            finally:
                self.playback.stop()
            playback = self.clock() - playback_start
            if not result.completed or result.underflows:
                raise ValueError(f"Playback incomplete or degraded (underflows={result.underflows}).")
            self.history.remember(transcript.text, reply)
            if self.agent is not None and agent_reply is not None:
                self.agent.accept(agent_reply)
            metric = TurnMetrics(
                utterance.pcm.duration_seconds, utterance.confirmation_delay_seconds,
                transcript.processing_seconds, llm_first_text,
                llm_seconds, audio.synthesis_seconds, playback, processing,
            )
            endpoint_ms = (
                "n/a" if metric.endpoint_confirmation_seconds is None
                else f"{metric.endpoint_confirmation_seconds * 1000:.0f} ms"
            )
            first_ms = (
                "n/a" if metric.llm_first_text_seconds is None
                else f"{metric.llm_first_text_seconds * 1000:.0f} ms"
            )
            full_ms = (
                "n/a" if metric.llm_response_seconds is None
                else f"{metric.llm_response_seconds * 1000:.0f} ms"
            )
            llm_label = "LLM plan" if self.agent is not None else "LLM full"
            self.notify(
                f"Turn timing | utterance={metric.utterance_seconds:.3f} s | endpoint={endpoint_ms} | "
                f"STT={metric.stt_seconds * 1000:.0f} ms | LLM first text={first_ms} | "
                f"{llm_label}={full_ms} | "
                f"TTS={metric.tts_seconds * 1000:.0f} ms | playback={metric.playback_seconds:.3f} s | "
                f"processing={metric.processing_seconds:.3f} s"
            )
            return metric
        except Exception as exc:
            raise VoiceAssistantError(stage, exc) from exc
