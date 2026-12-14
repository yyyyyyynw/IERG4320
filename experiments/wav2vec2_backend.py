"""Wav2Vec2 CTC backend, kept for reproducing the fine-tuning experiments.

The production app uses Whisper only (see `src/transcription.py`); this module
exists so `experiments/evaluate_models.py` can re-measure the fine-tuned
checkpoints against Whisper.
"""

from __future__ import annotations

import os

import torch
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.transcription import TARGET_SR, load_audio  # noqa: E402


def chunk_audio(y, sr=TARGET_SR, chunk_seconds=28.0, overlap_seconds=2.0):
    chunk = int(chunk_seconds * sr)
    hop = int((chunk_seconds - overlap_seconds) * sr)
    if len(y) <= chunk:
        return [y]
    chunks, start = [], 0
    while start < len(y):
        end = start + chunk
        chunks.append(y[start:end])
        if end >= len(y):
            break
        start += hop
    return chunks


class Wav2Vec2Transcriber:
    """Chunked CTC inference; the 2 s overlap is trimmed using CTC timestamps."""

    def __init__(self, model_name: str, device: str | None = None,
                 chunk_seconds: float = 28.0, overlap_seconds: float = 2.0):
        print(f"Loading Wav2Vec2 model: {model_name} ...")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = Wav2Vec2Processor.from_pretrained(model_name)
        self.model = Wav2Vec2ForCTC.from_pretrained(model_name).to(self.device).eval()
        self.chunk_seconds = chunk_seconds
        self.overlap_seconds = overlap_seconds
        print(f"Wav2Vec2 ready on {self.device}")

    @torch.inference_mode()
    def _decode_chunk(self, chunk, drop_prefix_seconds: float) -> str:
        inputs = self.processor(chunk, sampling_rate=TARGET_SR, return_tensors="pt")
        logits = self.model(inputs["input_values"].to(self.device)).logits[0]

        ids = torch.argmax(logits, dim=-1).tolist()
        frame_seconds = (len(chunk) / TARGET_SR) / max(1, len(ids))
        blank = self.processor.tokenizer.pad_token_id

        tokens, previous = [], None
        for frame, token in enumerate(ids):
            if token != previous and token != blank:
                if frame * frame_seconds >= drop_prefix_seconds:
                    tokens.append(token)
            previous = token
        return self.processor.tokenizer.decode(tokens, group_tokens=False)

    def transcribe(self, audio_path: str | os.PathLike) -> str:
        if not audio_path or not os.path.exists(audio_path):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        y = load_audio(audio_path, sr=TARGET_SR)
        if len(y) == 0:
            return ""
        chunks = chunk_audio(y, TARGET_SR, self.chunk_seconds, self.overlap_seconds)
        parts = [self._decode_chunk(c, self.overlap_seconds if i else 0.0) for i, c in enumerate(chunks)]
        return " ".join(p.strip() for p in parts if p.strip())
