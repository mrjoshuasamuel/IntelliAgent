"""Audio pipeline orchestrator with Smart VAD.

Uses Voice Activity Detection to trigger transcription at end-of-speech
instead of fixed intervals. Achieves 1-2s latency for transcript delivery.

Flow: audio → VAD detects speech end → transcribe utterance → emit entry
"""

import asyncio
import logging
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import Enum

import numpy as np

from audio.capture import AudioCapture
from audio.speaker_id import SpeakerIdentifier
from audio.transcriber import Transcriber

logger = logging.getLogger(__name__)

# VAD parameters
SPEECH_THRESHOLD = 0.015    # RMS above this = speech detected (filters background noise)
SILENCE_THRESHOLD = 0.008   # RMS below this = silence (end of utterance)
SILENCE_DURATION = 0.7      # seconds of silence to trigger end-of-speech
MIN_SPEECH_DURATION = 0.8   # minimum utterance length to transcribe
MAX_SPEECH_DURATION = 30.0  # force transcription if speech is this long
POLL_INTERVAL = 0.1         # how often to check for new audio (100ms)


class PipelineState(str, Enum):
    IDLE = "idle"
    STARTING = "starting"
    RECORDING = "recording"
    STOPPING = "stopping"
    STOPPED = "stopped"


@dataclass
class TranscriptEntry:
    id: str
    speaker: str
    speaker_index: int
    timestamp: str
    text: str


class AudioPipeline:
    def __init__(self) -> None:
        self._state = PipelineState.IDLE
        self._capture: AudioCapture | None = None
        self._transcriber: Transcriber | None = None
        self._speaker_id: SpeakerIdentifier | None = None
        self._task: asyncio.Task | None = None
        self._queue: asyncio.Queue[TranscriptEntry] = asyncio.Queue()
        self._executor = ThreadPoolExecutor(max_workers=2)
        self._entry_counter = 0
        self._start_time = 0.0
        self._recent_texts: list[str] = []

    @property
    def state(self) -> PipelineState:
        return self._state

    @property
    def queue(self) -> asyncio.Queue[TranscriptEntry]:
        return self._queue

    async def start(self, device: int | None = None) -> None:
        if self._state == PipelineState.RECORDING:
            return

        self._state = PipelineState.STARTING
        logger.info("Starting audio pipeline...")

        loop = asyncio.get_event_loop()

        if self._transcriber is None:
            logger.info("Initializing transcriber...")
            self._transcriber = await loop.run_in_executor(self._executor, Transcriber)

        if self._speaker_id is None:
            logger.info("Loading speaker encoder...")
            self._speaker_id = await loop.run_in_executor(self._executor, SpeakerIdentifier)

        self._capture = AudioCapture()
        self._capture.start(device=device)

        self._start_time = time.time()
        self._entry_counter = 0
        self._recent_texts = []

        self._task = asyncio.create_task(self._process_loop())
        self._state = PipelineState.RECORDING
        logger.info("Audio pipeline started (Smart VAD mode)")

    async def stop(self) -> None:
        if self._state != PipelineState.RECORDING:
            return

        self._state = PipelineState.STOPPING

        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

        if self._capture:
            self._capture.stop()
            self._capture = None

        if self._speaker_id:
            self._speaker_id.reset()

        self._state = PipelineState.STOPPED
        logger.info("Audio pipeline stopped")

    async def _process_loop(self) -> None:
        """Smart VAD loop: detect speech boundaries, transcribe complete utterances.

        State machine:
          WAITING → speech detected → SPEAKING
          SPEAKING → silence for SILENCE_DURATION → process utterance → WAITING
          SPEAKING → MAX_SPEECH_DURATION reached → process utterance → WAITING
        """
        last_processed_time = time.time()
        loop = asyncio.get_event_loop()

        # VAD state
        is_speaking = False
        speech_start_time = 0.0
        silence_start_time = 0.0

        while self._state == PipelineState.RECORDING:
            try:
                await asyncio.sleep(POLL_INTERVAL)

                # Get latest unprocessed audio
                chunks = self._capture.buffer.get_since(last_processed_time, source="mic")
                if not chunks:
                    continue

                # Analyze the latest chunk for speech activity
                latest_audio = chunks[-1].data
                rms = float(np.sqrt(np.mean(latest_audio ** 2)))
                now = time.time()

                if not is_speaking:
                    # WAITING state — look for speech onset
                    if rms >= SPEECH_THRESHOLD:
                        is_speaking = True
                        speech_start_time = chunks[0].timestamp
                        silence_start_time = 0.0
                        logger.debug("Speech detected (rms=%.4f)", rms)
                else:
                    # SPEAKING state — look for silence or max duration
                    speech_duration = now - speech_start_time

                    if rms < SILENCE_THRESHOLD:
                        # Silence detected
                        if silence_start_time == 0.0:
                            silence_start_time = now
                        silence_elapsed = now - silence_start_time
                    else:
                        # Still speaking — reset silence counter
                        silence_start_time = 0.0
                        silence_elapsed = 0.0

                    # Trigger transcription if:
                    # 1. Silence lasted long enough (end of utterance)
                    # 2. Speech exceeded max duration (force flush)
                    should_process = (
                        (silence_start_time > 0 and silence_elapsed >= SILENCE_DURATION)
                        or speech_duration >= MAX_SPEECH_DURATION
                    )

                    if should_process and speech_duration >= MIN_SPEECH_DURATION:
                        # Get all audio from speech start to now
                        speech_chunks = self._capture.buffer.get_since(speech_start_time, source="mic")
                        if speech_chunks:
                            audio = np.concatenate([c.data for c in speech_chunks])
                            last_processed_time = speech_chunks[-1].timestamp

                            logger.info("Utterance: %.1fs (rms=%.4f)", len(audio) / 16000, float(np.sqrt(np.mean(audio ** 2))))

                            # Process utterance
                            await self._process_utterance(audio, loop)

                        # Reset state
                        is_speaking = False
                        speech_start_time = 0.0
                        silence_start_time = 0.0

                    elif should_process:
                        # Too short — discard and reset
                        last_processed_time = chunks[-1].timestamp
                        is_speaking = False
                        speech_start_time = 0.0
                        silence_start_time = 0.0

            except asyncio.CancelledError:
                break
            except Exception:
                logger.exception("Error in audio processing loop")
                await asyncio.sleep(1.0)

    async def _process_utterance(self, audio: np.ndarray, loop: asyncio.AbstractEventLoop) -> None:
        """Transcribe and identify speaker for a complete utterance."""
        # Run speaker ID and transcription in parallel
        speaker_future = loop.run_in_executor(
            self._executor, self._speaker_id.identify, audio, 16000,
        )
        asr_future = loop.run_in_executor(
            self._executor, self._transcriber.transcribe, audio, 16000,
        )

        speaker_match, asr_segments = await asyncio.gather(speaker_future, asr_future)

        elapsed = time.time() - self._start_time
        timestamp = f"{int(elapsed // 3600):02d}:{int((elapsed % 3600) // 60):02d}:{int(elapsed % 60):02d}"

        for seg in asr_segments:
            text = seg.text.strip()
            if not text or self._is_duplicate(text):
                continue

            self._entry_counter += 1
            self._recent_texts.append(text.lower())
            if len(self._recent_texts) > 10:
                self._recent_texts.pop(0)

            entry = TranscriptEntry(
                id=str(uuid.uuid4()),
                speaker=speaker_match.name,
                speaker_index=max(0, speaker_match.speaker_id),
                timestamp=timestamp,
                text=text,
            )
            await self._queue.put(entry)
            logger.info("[%s] %s: %s", timestamp, speaker_match.name, text[:80])

    def _is_duplicate(self, text: str) -> bool:
        if not self._recent_texts:
            return False
        text_lower = text.lower().strip()
        text_words = set(text_lower.split())
        if not text_words:
            return True
        for prev in self._recent_texts:
            if text_lower == prev:
                return True
            if text_lower in prev or prev in text_lower:
                return True
            prev_words = set(prev.split())
            overlap = len(text_words & prev_words) / len(text_words)
            if overlap > 0.6:
                return True
        return False

    def get_status(self) -> dict:
        return {
            "state": self._state.value,
            "elapsed_seconds": self._capture.elapsed_seconds if self._capture else 0,
            "entries_produced": self._entry_counter,
            "transcriber_model": self._transcriber.model_info if self._transcriber else None,
        }
