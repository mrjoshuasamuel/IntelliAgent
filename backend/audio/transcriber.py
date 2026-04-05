"""ASR transcription with multi-provider support.

Provider priority:
1. faster-whisper (local) — always available, no API key needed, GPU-accelerated
2. Gemini API — if API key is configured, used as primary for better accuracy

Falls back automatically if the preferred provider fails.
"""

import io
import logging
import wave
from dataclasses import dataclass

import numpy as np

from indexer.settings import get_settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TranscriptSegment:
    text: str
    timestamp: float
    speaker: str
    speaker_id: int
    confidence: float
    source: str


def _audio_to_wav_bytes(audio: np.ndarray, sample_rate: int = 16000) -> bytes:
    """Convert float32 audio array to 16-bit PCM WAV bytes."""
    int16_data = (audio * 32767).clip(-32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(int16_data.tobytes())
    return buf.getvalue()


class Transcriber:
    """Multi-provider ASR transcriber.

    Uses faster-whisper (local) by default. If a Gemini API key is configured,
    uses Gemini for transcription with faster-whisper as fallback.
    """

    def __init__(self) -> None:
        self._silence_threshold = 0.003
        self._whisper_model = None
        self._gemini_client = None
        self._gemini_model = None
        self._provider = "whisper"  # default

        # Try to set up Gemini if key is available
        s = get_settings()
        gemini_key = s.get("gemini_api_key", "")
        if gemini_key:
            try:
                from google import genai
                self._gemini_client = genai.Client(api_key=gemini_key)
                self._gemini_model = s.get("gemini_model", "gemini-2.5-flash")
                self._provider = "gemini"
                logger.info("Transcriber: Gemini API configured (%s)", self._gemini_model)
            except Exception:
                logger.warning("Gemini setup failed, falling back to local whisper")

        # Always load faster-whisper as fallback (or primary if no Gemini)
        self._load_whisper()

    def _load_whisper(self) -> None:
        """Load faster-whisper model."""
        try:
            from faster_whisper import WhisperModel
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
            compute_type = "float16" if device == "cuda" else "int8"
            model_size = "small" if device == "cuda" else "base"

            logger.info("Loading faster-whisper: model=%s device=%s", model_size, device)
            self._whisper_model = WhisperModel(model_size, device=device, compute_type=compute_type)
            self._whisper_size = model_size
            self._whisper_device = device

            if self._provider != "gemini":
                self._provider = "whisper"
                logger.info("Transcriber: using local whisper (%s on %s)", model_size, device)
        except Exception:
            logger.exception("Failed to load faster-whisper")
            if self._provider != "gemini":
                raise RuntimeError("No ASR provider available: Gemini key not set and whisper failed to load")

    @property
    def model_info(self) -> str:
        if self._provider == "gemini":
            return f"gemini ({self._gemini_model}) + whisper fallback"
        return f"whisper ({self._whisper_size} on {self._whisper_device})"

    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> list[TranscriptSegment]:
        """Transcribe audio chunk. Tries primary provider, falls back if needed."""
        if len(audio) == 0:
            return []

        rms = float(np.sqrt(np.mean(audio ** 2)))
        if rms < self._silence_threshold:
            return []

        if self._provider == "gemini":
            result = self._transcribe_gemini(audio, sample_rate)
            if result is not None:
                return result
            logger.warning("Gemini transcription failed, falling back to whisper")

        return self._transcribe_whisper(audio, sample_rate)

    def _transcribe_gemini(self, audio: np.ndarray, sample_rate: int) -> list[TranscriptSegment] | None:
        """Transcribe via Gemini API. Returns None on failure."""
        if self._gemini_client is None:
            return None

        try:
            from google.genai import types

            wav_bytes = _audio_to_wav_bytes(audio, sample_rate)
            prompt = (
                "Transcribe this audio exactly as spoken. "
                "This is from a microphone in a meeting. "
                "Return only the transcript text, nothing else. "
                "If the audio is silent or unintelligible, return '[silence]'."
            )

            response = self._gemini_client.models.generate_content(
                model=self._gemini_model,
                contents=[
                    types.Content(
                        parts=[
                            types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav"),
                            types.Part.from_text(text=prompt),
                        ]
                    )
                ],
            )

            text = response.text.strip() if response.text else ""
            if not text or text.lower() in ("", "[silence]", "...", "[no speech]"):
                return []

            return [TranscriptSegment(
                text=text, timestamp=0.0, speaker="Unknown",
                speaker_id=-1, confidence=1.0, source="mic",
            )]
        except Exception:
            logger.exception("Gemini transcription error")
            return None

    def _transcribe_whisper(self, audio: np.ndarray, sample_rate: int) -> list[TranscriptSegment]:
        """Transcribe via local faster-whisper."""
        if self._whisper_model is None:
            return []

        try:
            segments, _info = self._whisper_model.transcribe(
                audio,
                language="en",
                beam_size=1,
                vad_filter=True,
                vad_parameters={
                    "min_silence_duration_ms": 500,
                    "speech_pad_ms": 200,
                    "threshold": 0.3,
                },
            )

            results: list[TranscriptSegment] = []
            for seg in segments:
                text = seg.text.strip()
                if not text:
                    continue
                results.append(TranscriptSegment(
                    text=text, timestamp=seg.start, speaker="Unknown",
                    speaker_id=-1, confidence=seg.avg_logprob, source="mic",
                ))
            return results
        except Exception:
            logger.exception("Whisper transcription error")
            return []
