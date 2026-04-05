"""Speaker identification using resemblyzer voice embeddings.

Uses d-vectors (256-dim) for speaker tracking. Identifies speakers by
comparing embeddings against enrolled profiles and auto-tracks new speakers.
Based on the proven approach from the voice_assistant reference project.
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from resemblyzer import VoiceEncoder, preprocess_wav

logger = logging.getLogger(__name__)

PROFILES_PATH = Path("./speakers.npz")
YOU_THRESHOLD = 0.75
OTHERS_THRESHOLD = 0.65
MIN_AUDIO_SECONDS = 1.0


@dataclass
class TrackedSpeaker:
    id: int
    label: str
    centroid: np.ndarray
    sample_count: int


@dataclass(frozen=True)
class SpeakerMatch:
    name: str
    speaker_id: int
    score: float
    is_known: bool


class SpeakerIdentifier:
    def __init__(self) -> None:
        logger.info("Loading resemblyzer voice encoder")
        self._encoder = VoiceEncoder()
        self._speakers: list[TrackedSpeaker] = []
        self._you_centroid: np.ndarray | None = None
        self._load_profile()

    def _load_profile(self) -> None:
        """Load enrolled 'You' profile from disk."""
        if PROFILES_PATH.exists():
            try:
                data = np.load(str(PROFILES_PATH), allow_pickle=True)
                self._you_centroid = data["centroid"]
                logger.info("Loaded voice profile for 'You'")
            except Exception:
                logger.exception("Failed to load voice profile")

    def _save_profile(self) -> None:
        """Save 'You' profile to disk."""
        if self._you_centroid is not None:
            np.savez(str(PROFILES_PATH), centroid=self._you_centroid)

    def _extract_embedding(self, audio: np.ndarray, sample_rate: int = 16000) -> np.ndarray | None:
        """Extract a 256-dim d-vector from audio."""
        if len(audio) < sample_rate * MIN_AUDIO_SECONDS:
            return None

        rms = float(np.sqrt(np.mean(audio ** 2)))
        if rms < 0.005:
            return None

        try:
            wav = preprocess_wav(audio, source_sr=sample_rate)
            embedding = self._encoder.embed_utterance(wav)
            return embedding
        except Exception:
            logger.exception("Embedding extraction failed")
            return None

    def enroll(self, audio: np.ndarray, sample_rate: int = 16000) -> bool:
        """Enroll the user's voice from an audio sample (10-30s recommended).

        Extracts embeddings from overlapping 3s windows, averages them.
        """
        if len(audio) < sample_rate * 3:
            logger.warning("Audio too short for enrollment (need ≥3s)")
            return False

        wav = preprocess_wav(audio, source_sr=sample_rate)

        # Extract embeddings from 3s windows with 1.5s stride
        window = int(sample_rate * 3)
        stride = int(sample_rate * 1.5)
        embeddings = []

        for start in range(0, len(wav) - window, stride):
            chunk = wav[start:start + window]
            rms = float(np.sqrt(np.mean(chunk ** 2)))
            if rms < 0.005:
                continue
            try:
                emb = self._encoder.embed_utterance(chunk)
                embeddings.append(emb)
            except Exception:
                continue

        if len(embeddings) < 3:
            logger.warning("Not enough valid segments for enrollment (%d found)", len(embeddings))
            return False

        centroid = np.mean(embeddings, axis=0)
        centroid = centroid / (np.linalg.norm(centroid) + 1e-8)
        self._you_centroid = centroid
        self._save_profile()
        logger.info("Enrolled 'You' with %d segments", len(embeddings))
        return True

    def identify(self, audio: np.ndarray, sample_rate: int = 16000) -> SpeakerMatch:
        """Identify a speaker from an audio chunk."""
        embedding = self._extract_embedding(audio, sample_rate)

        if embedding is None:
            return SpeakerMatch(name="Unknown", speaker_id=-1, score=0.0, is_known=False)

        emb_norm = embedding / (np.linalg.norm(embedding) + 1e-8)

        # Step 1: Check if it's "You"
        if self._you_centroid is not None:
            you_norm = self._you_centroid / (np.linalg.norm(self._you_centroid) + 1e-8)
            you_score = float(np.dot(emb_norm, you_norm))
            if you_score >= YOU_THRESHOLD:
                return SpeakerMatch(name="You", speaker_id=0, score=you_score, is_known=True)

        # Step 2: Check against tracked speakers
        best_match: TrackedSpeaker | None = None
        best_score = 0.0

        for speaker in self._speakers:
            s_norm = speaker.centroid / (np.linalg.norm(speaker.centroid) + 1e-8)
            score = float(np.dot(emb_norm, s_norm))
            if score > best_score:
                best_score = score
                best_match = speaker

        if best_match is not None and best_score >= OTHERS_THRESHOLD:
            # Update centroid with exponential moving average
            alpha = 1.0 / (best_match.sample_count + 1)
            best_match.centroid = (1 - alpha) * best_match.centroid + alpha * embedding
            best_match.sample_count += 1
            return SpeakerMatch(
                name=best_match.label,
                speaker_id=best_match.id,
                score=best_score,
                is_known=True,
            )

        # Step 3: Register new speaker
        new_id = len(self._speakers) + 1
        new_speaker = TrackedSpeaker(
            id=new_id,
            label=f"Person {new_id}",
            centroid=embedding.copy(),
            sample_count=1,
        )
        self._speakers.append(new_speaker)
        logger.info("Registered new speaker: %s", new_speaker.label)

        return SpeakerMatch(
            name=new_speaker.label,
            speaker_id=new_id,
            score=0.0,
            is_known=False,
        )

    def reset(self) -> None:
        """Reset tracked speakers (keeps 'You' profile)."""
        self._speakers.clear()

    @property
    def enrolled_speakers(self) -> list[str]:
        names = []
        if self._you_centroid is not None:
            names.append("You")
        names.extend(s.label for s in self._speakers)
        return names
