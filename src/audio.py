"""Audio loading / chunking helpers shared by every ASR backend."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List

import librosa
import numpy as np

TARGET_SR = 16_000  # both Wav2Vec2 and Whisper expect 16 kHz mono


def load_audio(path: str | Path, sr: int = TARGET_SR) -> np.ndarray:
    """Load an audio file as mono float32 at `sr`."""
    y, _ = librosa.load(str(path), sr=sr, mono=True)
    return np.asarray(y, dtype=np.float32)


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

    chunk = int(chunk_seconds * sr)
    hop = int((chunk_seconds - overlap_seconds) * sr)

    if len(y) <= chunk:
        return [y]

    chunks = []
    start = 0
    while start < len(y):
        end = start + chunk
        chunks.append(y[start:end])
        if end >= len(y):
            break
        start += hop
    return chunks


def merge_transcriptions(parts: Iterable[str], max_overlap_words: int = 12) -> str:
    """Join chunk transcripts, dropping words duplicated by the overlap.

    We look for the longest suffix of the text produced so far that is also a
    prefix of the next chunk and remove it. Cheap stand-in for forced alignment.
    """
    merged: List[str] = []
    for part in parts:
        words = part.split()
        if not words:
            continue
        if not merged:
            merged.extend(words)
            continue

        limit = min(max_overlap_words, len(merged), len(words))
        best = 0
        for k in range(limit, 0, -1):
            if merged[-k:] == words[:k]:
                best = k
                break
        merged.extend(words[best:])
    return " ".join(merged)
