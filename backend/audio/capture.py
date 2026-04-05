"""Audio capture and buffer using sounddevice.

Captures 16kHz mono audio into a timestamped chunk buffer.
Based on the reference voice_assistant architecture.
"""

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass

import numpy as np
import sounddevice as sd

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
CHANNELS = 1
DTYPE = "float32"
BLOCK_SIZE = 1600  # 100ms blocks at 16kHz


@dataclass
class AudioChunk:
    timestamp: float
    data: np.ndarray  # float32, shape (frames,)
    source: str  # "mic"


class AudioBuffer:
    """Ring buffer storing timestamped audio chunks."""

    def __init__(self, max_duration_sec: float = 120.0, sample_rate: int = SAMPLE_RATE) -> None:
        self._max_duration = max_duration_sec
        self._sample_rate = sample_rate
        self._chunks: deque[AudioChunk] = deque()
        self._lock = threading.Lock()

    def add(self, data: np.ndarray, source: str = "mic") -> None:
        chunk = AudioChunk(
            timestamp=time.time(),
            data=data.copy().flatten().astype(np.float32),
            source=source,
        )
        with self._lock:
            self._chunks.append(chunk)
            self._trim()

    def _trim(self) -> None:
        if not self._chunks:
            return
        cutoff = time.time() - self._max_duration
        while self._chunks and self._chunks[0].timestamp < cutoff:
            self._chunks.popleft()

    def get_since(self, since_timestamp: float, source: str | None = None) -> list[AudioChunk]:
        """Get all chunks since a given timestamp."""
        with self._lock:
            return [
                c for c in self._chunks
                if c.timestamp >= since_timestamp and (source is None or c.source == source)
            ]

    def get_last_n_seconds(self, seconds: float) -> np.ndarray:
        """Get concatenated audio from the last N seconds."""
        chunks = self.get_since(time.time() - seconds)
        if not chunks:
            return np.array([], dtype=np.float32)
        return np.concatenate([c.data for c in chunks])

    @property
    def duration_sec(self) -> float:
        with self._lock:
            if not self._chunks:
                return 0.0
            return sum(len(c.data) for c in self._chunks) / self._sample_rate


class AudioCapture:
    def __init__(self, sample_rate: int = SAMPLE_RATE) -> None:
        self._sample_rate = sample_rate
        self._buffer = AudioBuffer()
        self._stream: sd.InputStream | None = None
        self._running = False
        self._start_time = 0.0

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def buffer(self) -> AudioBuffer:
        return self._buffer

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @property
    def elapsed_seconds(self) -> float:
        if not self._running:
            return 0.0
        return time.time() - self._start_time

    def _audio_callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        if status:
            logger.warning("Audio callback status: %s", status)
        chunk = indata[:, 0].copy()  # mono
        self._buffer.add(chunk, source="mic")

    def start(self, device: int | None = None) -> None:
        """Start capturing audio from microphone."""
        if self._running:
            return

        if device is None:
            device = self._find_microphone()

        self._stream = sd.InputStream(
            samplerate=self._sample_rate,
            channels=CHANNELS,
            dtype=DTYPE,
            blocksize=BLOCK_SIZE,
            device=device,
            callback=self._audio_callback,
        )
        self._stream.start()
        self._running = True
        self._start_time = time.time()

        device_info = sd.query_devices(device if device is not None else sd.default.device[0])
        logger.info("Audio capture started on: %s (%dHz)", device_info["name"], self._sample_rate)

    def stop(self) -> None:
        """Stop capturing audio."""
        if not self._running:
            return
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        self._running = False
        logger.info("Audio capture stopped (%.1fs recorded)", self.elapsed_seconds)

    @staticmethod
    def _find_microphone() -> int | None:
        """Find a real microphone device, preferring hardware mics over virtual cables."""
        devices = sd.query_devices()
        mic_keywords = ("microphone", "mic input", "headset")
        skip_keywords = ("cable", "virtual", "voicemod", "vb-audio", "mapper", "primary")

        candidates = []
        for i, d in enumerate(devices):
            if d["max_input_channels"] <= 0:
                continue
            name_lower = d["name"].lower()
            is_real = any(kw in name_lower for kw in mic_keywords)
            is_virtual = any(kw in name_lower for kw in skip_keywords)
            if is_real and not is_virtual:
                candidates.append(i)

        if candidates:
            logger.info("Auto-detected microphone: %s (index %d)", devices[candidates[0]]["name"], candidates[0])
            return candidates[0]

        logger.warning("No real microphone found, using system default")
        return None

    @staticmethod
    def list_devices() -> list[dict]:
        """List available audio input devices."""
        devices = sd.query_devices()
        return [
            {"index": i, "name": d["name"], "channels": d["max_input_channels"]}
            for i, d in enumerate(devices)
            if d["max_input_channels"] > 0
        ]
