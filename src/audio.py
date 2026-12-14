"""Audio loading / chunking helpers shared by every ASR backend."""

from __future__ import annotations

from pathlib import Path
from typing import List

import librosa
import numpy as np

TARGET_SR = 16_000  # both Wav2Vec2 and Whisper expect 16 kHz mono


def load_audio(path: str | Path, sr: int = TARGET_SR) -> np.ndarray:
    """Load an audio file as mono float32 at `sr`."""
    y, _ = librosa.load(str(path), sr=sr, mono=True)
    return np.asarray(y, dtype=np.float32)


def chunk_windows(y: np.ndarray, sr: int, chunk_seconds: float, overlap_seconds: float):
    """Yield (start_sample, end_sample, chunk) for every window."""
    chunk = int(chunk_seconds * sr)
    hop = int((chunk_seconds - overlap_seconds) * sr)
    start = 0
    while start < len(y):
        end = min(len(y), start + chunk)
        yield start, end, y[start:end]
        if end >= len(y):
            break
        start += hop


def chunk_audio(
    y: np.ndarray,
    sr: int = TARGET_SR,
    chunk_seconds: float = 28.0,
    overlap_seconds: float = 2.0,
) -> List[np.ndarray]:
    """Split a long signal into overlapping windows.

    Wav2Vec2 runs global self-attention over the whole input, so feeding a full
    song (several minutes) both explodes memory and degrades accuracy.
    """
    if chunk_seconds <= 0:
        raise ValueError("chunk_seconds must be positive")
    if overlap_seconds < 0 or overlap_seconds >= chunk_seconds:
        raise ValueError("overlap_seconds must be in [0, chunk_seconds)")

    return [chunk for _, _, chunk in chunk_windows(y, sr, chunk_seconds, overlap_seconds)]
