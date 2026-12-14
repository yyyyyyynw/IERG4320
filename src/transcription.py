"""Wav2Vec2 CTC transcription with long-audio chunking."""

from __future__ import annotations

import os

import torch
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

from .audio import TARGET_SR, chunk_audio, load_audio


class AudioTranscriber:
    """Transcribes audio with a Wav2Vec2 CTC model.

    Audio is split into overlapping windows so a full-length song does not
    exhaust GPU memory. The overlap is removed using CTC frame timestamps
    rather than guessing which words repeat, which keeps genuinely repeated
    lyrics ("go hard, go hard") intact.
    """

    def __init__(
        self,
        model_name: str = "facebook/wav2vec2-base-960h",
        device: str | None = None,
        chunk_seconds: float = 28.0,
        overlap_seconds: float = 2.0,
    ):
        print(f"Loading Wav2Vec2 model: {model_name} ...")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = Wav2Vec2Processor.from_pretrained(model_name)
        self.model = Wav2Vec2ForCTC.from_pretrained(model_name).to(self.device)
        self.model.eval()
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

        tokens = []
        previous = None
        for frame, token in enumerate(ids):
            if token != previous and token != blank:
                if frame * frame_seconds >= drop_prefix_seconds:
                    tokens.append(token)
            previous = token

        return self.processor.tokenizer.decode(tokens, group_tokens=False)

    def transcribe(self, audio_path: str | os.PathLike) -> str:
        if not audio_path or not os.path.exists(audio_path):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        return self.transcribe_waveform(load_audio(audio_path, sr=TARGET_SR))

    def transcribe_waveform(self, y, sr: int = TARGET_SR) -> str:
        """Transcribe an in-memory mono waveform."""
        if y is None or len(y) == 0:
            return ""
        if sr != TARGET_SR:
            import librosa

            y = librosa.resample(y, orig_sr=sr, target_sr=TARGET_SR)

        chunks = chunk_audio(
            y,
            sr=TARGET_SR,
            chunk_seconds=self.chunk_seconds,
            overlap_seconds=self.overlap_seconds,
        )
        parts = [
            self._decode_chunk(chunk, self.overlap_seconds if i else 0.0)
            for i, chunk in enumerate(chunks)
        ]
        return " ".join(p.strip() for p in parts if p.strip())
