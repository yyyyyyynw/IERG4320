"""Shared end-to-end pipeline used by both the CLI and the Gradio app."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

from .evaluation import score_transcript
from .separation import separate_stems
from .transcription import DEFAULT_MODEL, WhisperTranscriber
from .visualization import plot_waveform

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_NAME = DEFAULT_MODEL


def build_transcriber(model_name: str = MODEL_NAME, device: str | None = None) -> WhisperTranscriber:
    return WhisperTranscriber(model_name, device=device)


def run_pipeline(
    audio_path: str,
    output_dir: str,
    model_name: str = MODEL_NAME,
    ground_truth: str | None = None,
    separate: bool = True,
    transcriber: object | None = None,
    progress: Callable[[float, str], None] | None = None,
) -> dict:
    """Separate the song, transcribe the vocals and optionally score the result.

    `transcriber` lets the web app reuse an already-loaded model.
    """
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

    report(0.62, f"Transcribing with {model_name} ...")
    t = time.perf_counter()
    try:
        asr = transcriber or build_transcriber(model_name)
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
