"""Audio loading helper."""

from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np

TARGET_SR = 16_000  # Whisper expects 16 kHz mono


def load_audio(path: str | Path, sr: int = TARGET_SR) -> np.ndarray:
    """Load an audio file as mono float32 at `sr`."""
    y, _ = librosa.load(str(path), sr=sr, mono=True)
    return np.asarray(y, dtype=np.float32)
