"""Gradio demo: upload a song, separate the vocals, transcribe lyrics.

Models are loaded lazily and cached, so the first request pays the load cost and
later requests are fast. Outputs go to a per-request folder under output_webapp.
"""

from __future__ import annotations

import os
import shutil
import time
import uuid

import gradio as gr
import pandas as pd

from src.pipeline import (DEFAULT_MODEL, MODEL_REGISTRY, PROJECT_ROOT,
                          available_models, build_transcriber, run_pipeline)

OUTPUT_DIR = PROJECT_ROOT / "output_webapp"
MAX_OUTPUT_AGE_HOURS = 24

_MODEL_CACHE: dict[str, object] = {}


def _get_transcriber(key: str):
    if key not in _MODEL_CACHE:
        _MODEL_CACHE[key] = build_transcriber(key)
    return _MODEL_CACHE[key]


def cleanup_outputs(max_age_hours: float = MAX_OUTPUT_AGE_HOURS) -> None:
    """Delete per-request folders left over from earlier runs."""
    if not OUTPUT_DIR.exists():
        return
    cutoff = time.time() - max_age_hours * 3600
    for child in OUTPUT_DIR.iterdir():
        try:
            if child.is_dir() and child.stat().st_mtime < cutoff:
                shutil.rmtree(child, ignore_errors=True)
        except OSError:
            pass


def process_song(audio_file, ground_truth_text, model_keys, separate, progress=gr.Progress()):
    if audio_file is None:
        return (None, None, None, "", pd.DataFrame(), None, "Please upload an audio file first.")
    if not model_keys:
        return (None, None, None, "", pd.DataFrame(), None, "Please select at least one model.")

    cleanup_outputs()
    request_dir = OUTPUT_DIR / uuid.uuid4().hex
    request_dir.mkdir(parents=True, exist_ok=True)

    logs: list[str] = []

    def on_progress(frac: float, message: str) -> None:
        logs.append(message)
        progress(frac, desc=message)

    try:
        result = run_pipeline(
            audio_path=audio_file,
            output_dir=str(request_dir),
            models=model_keys,
            ground_truth=(ground_truth_text or "").strip() or None,
            separate=bool(separate),
            transcriber_factory=_get_transcriber,
            progress=on_progress,
        )
    except Exception as exc:  # never leave the UI hanging
        logs.append(f"Pipeline failed: {exc}")
        return (None, None, None, "", pd.DataFrame(), None, "\n".join(logs))

    transcripts_md = []
    for key, text in result["transcripts"].items():
        transcripts_md.append(f"### {MODEL_REGISTRY[key]['label']}\n{text or '_(empty)_'}")

    rows = [
        {
            "Model": MODEL_REGISTRY[key]["label"],
            "WER (%)": round(score["wer"] * 100, 2),
            "CER (%)": round(score["cer"] * 100, 2),
            "Words": score["hyp_words"],
        }
        for key, score in result["scores"].items()
    ]
    score_table = pd.DataFrame(rows, columns=["Model", "WER (%)", "CER (%)", "Words"])

    logs.append("")
    for key, msg in result["errors"].items():
        logs.append(f"ERROR {key}: {msg}")
    logs.append(f"Timings: {result['timings']}")
    logs.append(f"Output folder: {request_dir}")

    return (
        result["waveform_original"],
        result["vocals_path"],
        result["waveform_vocals"],
        "\n\n".join(transcripts_md),
        score_table,
        result["wer_plot"],
        "\n".join(logs),
    )


def build_ui() -> gr.Blocks:
    models = available_models()
    choices = [(spec["label"], key) for key, spec in models.items()]
    default = [DEFAULT_MODEL] if DEFAULT_MODEL in models else [choices[0][1]]

    with gr.Blocks(title="IERG4320 - Lyric Extraction") as demo:
        gr.Markdown("# IERG4320 Project: Lyric Extraction from Songs")
        gr.Markdown(
            "Upload a song, optionally paste the correct lyrics to score the result, "
            "then pick one or more ASR models to compare.\n\n"
            "**Pipeline:** Demucs vocal separation → chunked ASR → WER/CER."
        )

        with gr.Row():
            with gr.Column(scale=1):
                audio_input = gr.Audio(type="filepath", label="Upload song")
                gt_input = gr.Textbox(
                    lines=5, label="Correct lyrics (optional, for WER/CER)",
                    placeholder="Paste the ground-truth lyrics here...",
                )
                model_input = gr.CheckboxGroup(choices=choices, value=default, label="Models")
                separate_input = gr.Checkbox(value=True, label="Separate vocals with Demucs first")
                submit_btn = gr.Button("Start processing", variant="primary")

            with gr.Column(scale=2):
                log_output = gr.Textbox(label="Progress log", lines=8, interactive=False)
                transcripts_output = gr.Markdown(label="Transcripts")

        scores_output = gr.Dataframe(
            label="Scores",
            headers=["Model", "WER (%)", "CER (%)", "Words"],
            column_widths=["50%", "16%", "16%", "12%"],
            interactive=False,
            wrap=True,
        )

        with gr.Row():
            original_waveform_output = gr.Image(label="Original waveform")
            vocal_waveform_output = gr.Image(label="Separated vocal waveform")
            wer_plot_output = gr.Image(label="WER comparison")

        vocal_audio_output = gr.Audio(label="Separated vocals (intermediate result)")

        submit_btn.click(
            fn=process_song,
            inputs=[audio_input, gt_input, model_input, separate_input],
            outputs=[
                original_waveform_output,
                vocal_audio_output,
                vocal_waveform_output,
                transcripts_output,
                scores_output,
                wer_plot_output,
                log_output,
            ],
        )
    return demo


if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    cleanup_outputs(max_age_hours=72)
    iface = build_ui()
    iface.queue(default_concurrency_limit=1, max_size=8)
    iface.launch()
