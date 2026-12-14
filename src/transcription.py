"""Whisper transcription (the project's single production ASR model).

Whisper wins on both of our evaluation sets - real pop songs (27.6% WER vs 87%
for Wav2Vec2 base-960h) and held-out synthetic singing (37.9% vs 67.0%) - so it
is the only model wired into the app. The Wav2Vec2 fine-tuning experiment lives
in `experiments/` for reference.
"""

from __future__ import annotations

import os

import torch
from transformers import pipeline

from .audio import TARGET_SR, load_audio

# 769M params would not fit comfortably next to Demucs on a 6 GB GPU.
DEFAULT_MODEL = "openai/whisper-small.en"


class WhisperTranscriber:
    """Long-form transcription with a Hugging Face Whisper checkpoint.

    The Transformers pipeline handles chunking and stride internally, so a
    full-length song never goes through the model in one piece.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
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

        # no_repeat_ngram_size stops the "duh duh duh ..." hallucination loops
        # Whisper falls into on instrumentals and noise (mean WER 120% -> 39%).
        generate_kwargs = {"no_repeat_ngram_size": 5}
        if not self.is_english_only:
            generate_kwargs.update({"task": "transcribe", "language": self.language})

        kwargs = {
            "chunk_length_s": 30,
            "stride_length_s": 5,
            "batch_size": self.batch_size,
            "return_timestamps": False,
            "generate_kwargs": generate_kwargs,
        }
        result = self.pipe({"array": y, "sampling_rate": sr}, **kwargs)
        return result["text"].strip().lower()

    def transcribe(self, audio_path: str | os.PathLike) -> str:
        if not audio_path or not os.path.exists(audio_path):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        return self.transcribe_waveform(load_audio(audio_path, sr=TARGET_SR))
