"""Shared end-to-end pipeline used by both the CLI and the Gradio app."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Dict, Iterable

from .evaluation import score_transcript
from .separation import separate_vocals_demucs
from .visualization import plot_wer_comparison, plot_waveform

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

# key -> {label, backend, model}
MODEL_REGISTRY: Dict[str, dict] = {
    "whisper": {
        "label": "Whisper small.en (zero-shot)",
        "backend": "whisper",
        "model": "openai/whisper-small.en",
    },
    "base": {
        "label": "Wav2Vec2 base-960h",
        "backend": "wav2vec2",
        "model": "facebook/wav2vec2-base-960h",
    },
    "finetuned-v1": {
        "label": "Wav2Vec2 fine-tuned v1 (20 real clips)",
        "backend": "wav2vec2",
        "model": str(MODELS_DIR / "my_finetuned_model"),
    },
    "finetuned-v2": {
        "label": "Wav2Vec2 fine-tuned v2 (LAION singing)",
        "backend": "wav2vec2",
        "model": str(MODELS_DIR / "wav2vec2_singing"),
    },
}

DEFAULT_MODEL = "whisper"


def available_models() -> Dict[str, dict]:
    """Registry entries whose local weights actually exist on disk."""
    out = {}
    for key, spec in MODEL_REGISTRY.items():
        model_path = Path(spec["model"])
        if model_path.is_absolute() and not model_path.exists():
            continue
        out[key] = spec
    return out


def build_transcriber(key: str, device: str | None = None):
    spec = MODEL_REGISTRY[key]
    if spec["backend"] == "wav2vec2":
        from .transcription import AudioTranscriber

        return AudioTranscriber(spec["model"], device=device)
    if spec["backend"] == "whisper":
        from .whisper_transcriber import WhisperTranscriber

        return WhisperTranscriber(spec["model"], device=device)
    raise ValueError(f"Unknown backend: {spec['backend']}")


def run_pipeline(
    audio_path: str,
    output_dir: str,
    models: Iterable[str] = (DEFAULT_MODEL,),
    ground_truth: str | None = None,
    separate: bool = True,
    transcriber_factory: Callable[[str], object] | None = None,
    progress: Callable[[float, str], None] | None = None,
) -> dict:
    """Run separation + transcription + evaluation.

    `transcriber_factory` lets the web app reuse already-loaded models; the CLI
    passes nothing and models are loaded on demand.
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
        "source_path": audio_path,
        "waveform_original": None,
        "waveform_vocals": None,
        "transcripts": {},
        "scores": {},
        "errors": {},
        "wer_plot": None,
        "timings": {},
        "log": [],
        "output_dir": str(out),
    }

    def log(message: str) -> None:
        result["log"].append(message)

    t0 = time.perf_counter()
    report(0.02, "Generating original waveform ...")
    result["waveform_original"] = plot_waveform(
        audio_path, str(out / "1_original_waveform.png"), "Original Waveform"
    )

    if separate:
        report(0.08, "Separating vocals with Demucs (this can take a few minutes) ...")
        t = time.perf_counter()
        vocals = separate_vocals_demucs(audio_path, str(out))
        result["timings"]["separation_seconds"] = round(time.perf_counter() - t, 1)
        if vocals:
            result["vocals_path"] = vocals
            result["source_path"] = vocals
            report(0.55, "Separated vocals. Plotting vocal waveform ...")
            result["waveform_vocals"] = plot_waveform(
                vocals, str(out / "2_vocal_waveform.png"), "Separated Vocals Waveform"
            )
            log("Vocal separation: OK")
        else:
            log("Vocal separation failed - falling back to the original mix.")
            report(0.4, "Separation failed; transcribing the original mix instead.")
    else:
        log("Vocal separation disabled; transcribing the original mix.")

    transcription_source = result["source_path"]
    models = list(models) or [DEFAULT_MODEL]

    for index, key in enumerate(models):
        label = MODEL_REGISTRY.get(key, {}).get("label", key)
        frac = 0.6 + 0.3 * index / max(1, len(models))
        report(frac, f"Transcribing with {label} ...")
        t = time.perf_counter()
        try:
            transcriber = (
                transcriber_factory(key) if transcriber_factory else build_transcriber(key)
            )
            text = transcriber.transcribe(transcription_source)
            result["transcripts"][key] = text
            log(f"{label}: {text}")
        except Exception as exc:  # keep the rest of the pipeline alive
            result["errors"][key] = f"{type(exc).__name__}: {exc}"
            log(f"{label}: FAILED ({exc})")
        result["timings"][f"asr_{key}_seconds"] = round(time.perf_counter() - t, 1)

    if ground_truth and ground_truth.strip():
        report(0.93, "Scoring transcripts (WER / CER) ...")
        for key, text in result["transcripts"].items():
            result["scores"][key] = score_transcript(ground_truth, text)
        if len(result["scores"]) >= 2:
            result["wer_plot"] = plot_wer_comparison(
                {MODEL_REGISTRY[k]["label"]: v["wer"] for k, v in result["scores"].items()},
                str(out / "3_wer_comparison.png"),
            )
    else:
        log("No ground truth provided; skipping WER/CER.")

    result["timings"]["total_seconds"] = round(time.perf_counter() - t0, 1)
    report(1.0, "Done.")
    return result
