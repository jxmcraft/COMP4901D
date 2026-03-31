"""Sliding-window audio capture from WAV files or optional microphone."""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Optional

import numpy as np

from anomaly_monitor import config


class AudioCapture:
    """Yield fixed-length audio windows at a given step (half-overlap by default)."""

    def __init__(
        self,
        file_path: Optional[str | Path] = None,
        use_mic: bool = False,
        sample_rate: int = config.SAMPLE_RATE,
        window_sec: float = config.WINDOW_SEC,
        step_sec: float = config.STEP_SEC,
    ) -> None:
        self._file_path = Path(file_path) if file_path else None
        self._use_mic = use_mic
        self.sample_rate = sample_rate
        self.window_samples = int(window_sec * sample_rate)
        self.step_samples = int(step_sec * sample_rate)
        self._wav: Optional[wave.Wave_read] = None
        self._buffer = np.array([], dtype=np.float32)
        self._mic_stream = None
        self._pyaudio = None

    def start(self) -> None:
        if self._use_mic:
            self._start_mic()
            return
        if self._file_path is None:
            raise ValueError("file_path required when use_mic is False")
        self._wav = wave.open(str(self._file_path), "rb")
        if self._wav.getnchannels() != 1:
            raise ValueError("Only mono WAV is supported")
        if self._wav.getsampwidth() != 2:
            raise ValueError("Only 16-bit PCM WAV is supported")
        if self._wav.getframerate() != self.sample_rate:
            raise ValueError(
                f"WAV sample rate {self._wav.getframerate()} != expected {self.sample_rate}"
            )

    def _start_mic(self) -> None:
        try:
            import pyaudio
        except ImportError as e:
            raise RuntimeError("PyAudio is required for microphone mode") from e
        self._pyaudio = pyaudio.PyAudio()
        self._mic_stream = self._pyaudio.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=self.sample_rate,
            input=True,
            frames_per_buffer=config.CHUNK,
        )

    def _read_file_frames(self, n: int) -> np.ndarray:
        assert self._wav is not None
        raw = self._wav.readframes(n)
        if not raw:
            return np.array([], dtype=np.float32)
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        return audio

    def _read_mic_frames(self, n: int) -> np.ndarray:
        assert self._mic_stream is not None
        need_bytes = n * 2
        raw = self._mic_stream.read(need_bytes, exception_on_overflow=False)
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        return audio

    def get_window(self) -> Optional[np.ndarray]:
        """Return the next window of length window_samples, or None if EOF (file mode)."""
        while len(self._buffer) < self.window_samples:
            if self._use_mic:
                chunk = self._read_mic_frames(config.CHUNK)
            else:
                chunk = self._read_file_frames(config.CHUNK)
            if chunk.size == 0:
                if len(self._buffer) < self.window_samples:
                    return None
                break
            self._buffer = np.concatenate([self._buffer, chunk])

        window = self._buffer[: self.window_samples].copy()
        self._buffer = self._buffer[self.step_samples :]
        return window

    def close(self) -> None:
        if self._wav is not None:
            self._wav.close()
            self._wav = None
        if self._mic_stream is not None:
            self._mic_stream.stop_stream()
            self._mic_stream.close()
            self._mic_stream = None
        if self._pyaudio is not None:
            self._pyaudio.terminate()
            self._pyaudio = None
        self._buffer = np.array([], dtype=np.float32)
