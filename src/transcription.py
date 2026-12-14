"""Wav2Vec2 CTC transcription with long-audio chunking."""

from __future__ import annotations

import os

import torch
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

from .audio import TARGET_SR, chunk_audio, load_audio, merge_transcriptions


class AudioTranscriber:
    """Transcribes audio with a Wav2Vec2 CTC model.

    Audio is split into overlapping windows before being fed to the model so a
    full-length song does not exhaust GPU memory.
    """

    def __init__(
        self,
        model_name: str = "facebook/wav2vec2-base-960h",
        device: str | None = None,
        chunk_seconds: float = 28.0,
        overlap_seconds: float = 2.0,
        batch_size: int = 4,
    ):
        print(f"Loading Wav2Vec2 model: {model_name} ...")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = Wav2Vec2Processor.from_pretrained(model_name)
        self.model = Wav2Vec2ForCTC.from_pretrained(model_name).to(self.device)
        self.model.eval()
        self.chunk_seconds = chunk_seconds
        self.overlap_seconds = overlap_seconds
        self.batch_size = batch_size
        print(f"Wav2Vec2 ready on {self.device}")

    @torch.inference_mode()
    def _transcribe_chunks(self, chunks: list) -> list[str]:
        texts: list[str] = []
        for i in range(0, len(chunks), self.batch_size):
            batch = chunks[i : i + self.batch_size]
            inputs = self.processor(
                batch,
                sampling_rate=TARGET_SR,
                return_tensors="pt",
                padding=True,
                return_attention_mask=True,
            )
            input_values = inputs["input_values"].to(self.device)
            attention_mask = inputs.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(self.device)

            logits = self.model(input_values, attention_mask=attention_mask).logits
            predicted_ids = torch.argmax(logits, dim=-1)
            texts.extend(t.lower() for t in self.processor.batch_decode(predicted_ids))
        return texts

    def transcribe(self, audio_path: str | os.PathLike) -> str:
        if not audio_path or not os.path.exists(audio_path):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        y = load_audio(audio_path, sr=TARGET_SR)
        return self.transcribe_waveform(y)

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
        return merge_transcriptions(self._transcribe_chunks(chunks)).strip()
