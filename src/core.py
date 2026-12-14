"""Core: text normalisation, WER/CER, waveform plotting and the end-to-end pipeline.

Heavy dependencies (torch / Whisper) are imported lazily so the text utilities
can be used and unit-tested without loading a model.
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Callable

import jiwer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_NAME = "openai/whisper-small.en"

_BRACKETS = re.compile(r"\[[^\]]*\]|\([^)]*\)")
_APOSTROPHES = re.compile(r"['\u2018\u2019\u02bc]")
_NON_WORD = re.compile(r"[^a-z0-9\s]")
_SPACES = re.compile(r"\s+")
_DIGITS = {
    "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
    "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine",
}
_DIGIT_RE = re.compile(r"\d")


def normalize_text(text: str) -> str:
    """Lowercase, drop bracketed tags and punctuation, collapse whitespace.

    Apostrophes are deleted (not replaced by a space) so "I'm" and "im" compare
    equal, which is the usual convention when scoring ASR output.
    """
    if not text:
        return ""
    text = text.lower()
    text = _BRACKETS.sub(" ", text)
    text = _APOSTROPHES.sub("", text)
    text = _NON_WORD.sub(" ", text)
    return _SPACES.sub(" ", text).strip()


def clean_for_vocab(text: str, tokenizer) -> str:
    """Map free text onto a CTC tokenizer's vocabulary (used by experiments/).

    facebook/wav2vec2-base-960h has an UPPERCASE-only vocab with
    `do_lower_case=False`, so lowercase lyrics silently become `<unk>`. That bug
    made the original fine-tune collapse to blank output. Digits are not in the
    vocab either, so they are spelled out.
    """
    text = normalize_text(text)
    text = _DIGIT_RE.sub(lambda m: f" {_DIGITS[m.group()]} ", text)
    text = " ".join(text.split())
    if not getattr(tokenizer, "do_lower_case", True):
        text = text.upper()
    return text


def score_transcript(reference: str, hypothesis: str) -> dict:
    """WER/CER plus word counts for one (reference, hypothesis) pair."""
    ref = normalize_text(reference)
    hyp = normalize_text(hypothesis)

    if not ref:
        wer = 0.0 if not hyp else 1.0
        return {"wer": wer, "cer": wer, "ref_words": 0, "hyp_words": len(hyp.split())}
    if not hyp:
        return {"wer": 1.0, "cer": 1.0, "ref_words": len(ref.split()), "hyp_words": 0}

    return {
        "wer": float(jiwer.wer(ref, hyp)),
        "cer": float(jiwer.cer(ref, hyp)),
        "ref_words": len(ref.split()),
        "hyp_words": len(hyp.split()),
    }


def plot_waveform(audio_path: str, output_path: str, title: str = "Audio Waveform") -> str | None:
    """Save a waveform PNG. Never raises: a failed plot must not stop the pipeline."""
    import matplotlib

    matplotlib.use("Agg")
    import librosa
    import matplotlib.pyplot as plt

    print(f"Generating waveform plot for {audio_path} ...")
    try:
        y, sr = librosa.load(audio_path, sr=None)
        fig, ax = plt.subplots(figsize=(12, 4))
        librosa.display.waveshow(y, sr=sr, alpha=0.8, ax=ax)
        ax.set_title(title)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Amplitude")
        fig.tight_layout()
        fig.savefig(output_path, dpi=120)
        plt.close(fig)
        return output_path
    except Exception as exc:
        print(f"Could not generate waveform for {audio_path}: {exc}")
        plt.close("all")
        return None


def build_transcriber(device: str | None = None):
    from .transcription import WhisperTranscriber

    return WhisperTranscriber(MODEL_NAME, device=device)


def run_pipeline(
    audio_path: str,
    output_dir: str,
    ground_truth: str | None = None,
    separate: bool = True,
    transcriber: object | None = None,
    progress: Callable[[float, str], None] | None = None,
) -> dict:
    """Separate stems, transcribe the vocals and optionally score the lyrics.

    `transcriber` lets the web app reuse an already-loaded model.
    """
    from .separation import separate_stems

    audio_path = str(audio_path)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    def report(frac: float, message: str) -> None:
        print(message)
        if progress:
            progress(min(max(frac, 0.0), 1.0), message)

    result: dict = {
        "audio_path": audio_path,
        "vocals_path": None,
        "instrumental_path": None,
        "transcription_source": audio_path,
        "waveform_original": None,
        "waveform_vocals": None,
        "transcript": "",
        "score": None,
        "errors": [],
        "timings": {},
        "log": [],
        "output_dir": str(out),
    }

    def log(message: str) -> None:
        result["log"].append(message)

    t0 = time.perf_counter()

    report(0.03, "Generating original waveform ...")
    result["waveform_original"] = plot_waveform(
        audio_path, str(out / "1_original_waveform.png"), "Original Song Waveform"
    )

    if separate:
        report(0.08, "Separating vocals / instrumental with Demucs ...")
        t = time.perf_counter()
        stems = separate_stems(audio_path, str(out))
        result["timings"]["separation_seconds"] = round(time.perf_counter() - t, 1)
        if stems:
            result["vocals_path"] = stems.vocals
            result["instrumental_path"] = stems.instrumental
            result["transcription_source"] = stems.vocals
            log("Stems separated: vocals + instrumental")
            report(0.55, "Plotting vocal waveform ...")
            result["waveform_vocals"] = plot_waveform(
                stems.vocals, str(out / "2_vocal_waveform.png"), "Separated Vocals Waveform"
            )
        else:
            log("Separation failed - transcribing the original mix instead.")
            report(0.4, "Separation failed; transcribing the original mix.")
    else:
        log("Separation disabled; transcribing the original mix.")

    report(0.62, f"Transcribing with {MODEL_NAME} ...")
    t = time.perf_counter()
    try:
        asr = transcriber or build_transcriber()
        result["transcript"] = asr.transcribe(result["transcription_source"])
        log(result["transcript"])
    except Exception as exc:  # keep the UI alive
        result["errors"].append(f"{type(exc).__name__}: {exc}")
        log(f"Transcription failed: {exc}")
    result["timings"]["asr_seconds"] = round(time.perf_counter() - t, 1)

    if ground_truth and ground_truth.strip() and result["transcript"]:
        report(0.93, "Scoring transcript (WER / CER) ...")
        result["score"] = score_transcript(ground_truth, result["transcript"])
    else:
        log("No ground truth provided; skipping WER/CER.")

    result["timings"]["total_seconds"] = round(time.perf_counter() - t0, 1)
    report(1.0, "Done.")
    return result
