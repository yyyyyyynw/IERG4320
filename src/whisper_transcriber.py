"""Whisper backend (zero-shot) used as the strong baseline."""

from __future__ import annotations

import os

import torch
from transformers import pipeline

from .audio import TARGET_SR, load_audio


class WhisperTranscriber:
    """Long-form transcription with a Hugging Face Whisper checkpoint.

    Whisper is trained on 680k h of weakly supervised audio (including some
    singing) and ships an internal language model, which makes it a much
    stronger zero-shot baseline for lyrics than a LibriSpeech CTC model.
    The Transformers pipeline handles chunking and stride internally.
    """

    def __init__(
        self,
        model_name: str = "openai/whisper-small.en",
        device: str | None = None,
        batch_size: int = 8,
        language: str = "en",
    ):
        print(f"Loading Whisper model: {model_name} ...")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = model_name
        self.batch_size = batch_size
        # `.en` checkpoints are English-only: passing task/language is an error.
        self.is_english_only = model_name.endswith(".en")
        self.language = None if self.is_english_only else language

        self.pipe = pipeline(
            "automatic-speech-recognition",
            model=model_name,
            device=0 if self.device == "cuda" else -1,
            dtype=torch.float16 if self.device == "cuda" else torch.float32,
            ignore_warning=True,
        )
        print(f"Whisper ready on {self.device}")

    def transcribe_waveform(self, y, sr: int = TARGET_SR) -> str:
        if y is None or len(y) == 0:
            return ""

        generate_kwargs = {"no_repeat_ngram_size": 5}
        if not self.is_english_only:
            generate_kwargs.update({"task": "transcribe", "language": self.language})

        kwargs = {
            "chunk_length_s": 30,
            "stride_length_s": 5,
            "batch_size": self.batch_size,
            "return_timestamps": False,
        }
        if generate_kwargs:
            kwargs["generate_kwargs"] = generate_kwargs

        result = self.pipe({"array": y, "sampling_rate": sr}, **kwargs)
        return result["text"].strip().lower()

    def transcribe(self, audio_path: str | os.PathLike) -> str:
        if not audio_path or not os.path.exists(audio_path):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        return self.transcribe_waveform(load_audio(audio_path, sr=TARGET_SR))
