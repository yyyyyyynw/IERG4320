"""Gradio demo: upload a song, get the lyrics, the vocal stem and the instrumental.

The Whisper model is loaded lazily on the first request and then cached, so
later requests are fast. Each request writes to its own folder under
output_webapp/.
"""

from __future__ import annotations

import shutil
import time
import uuid
from pathlib import Path

import gradio as gr
import pandas as pd

from src.pipeline import MODEL_NAME, PROJECT_ROOT, build_transcriber, run_pipeline

OUTPUT_DIR = PROJECT_ROOT / "output_webapp"
MAX_OUTPUT_AGE_HOURS = 24

_transcriber = None


def _get_transcriber():
    global _transcriber
    if _transcriber is None:
        _transcriber = build_transcriber()
    return _transcriber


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


def process_song(audio_file, ground_truth_text, separate, progress=gr.Progress()):
    if audio_file is None:
        return (None, None, None, None, "_Upload an audio file first._", pd.DataFrame(), "")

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
            model_name=MODEL_NAME,
            ground_truth=(ground_truth_text or "").strip() or None,
            separate=bool(separate),
            transcriber=_get_transcriber(),
            progress=on_progress,
        )
    except Exception as exc:  # never leave the UI hanging
        logs.append(f"Pipeline failed: {exc}")
        return (None, None, None, None, "_Pipeline failed._", pd.DataFrame(), "\n".join(logs))

    transcript_md = result["transcript"] or "_(nothing transcribed)_"

    rows = []
    if result["score"]:
        rows.append({
            "WER (%)": round(result["score"]["wer"] * 100, 2),
            "CER (%)": round(result["score"]["cer"] * 100, 2),
            "Words": result["score"]["hyp_words"],
            "Reference words": result["score"]["ref_words"],
        })
    score_table = pd.DataFrame(rows, columns=["WER (%)", "CER (%)", "Words", "Reference words"])

    logs.append("")
    for err in result["errors"]:
        logs.append(f"ERROR: {err}")
    logs.append(f"Timings: {result['timings']}")
    logs.append(f"Output folder: {request_dir}")

    return (
        result["waveform_original"],
        result["vocals_path"],
        result["instrumental_path"],
        result["waveform_vocals"],
        transcript_md,
        score_table,
        "\n".join(logs),
    )


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="IERG4320 - Lyric Extraction") as demo:
        gr.Markdown("# IERG4320 Project: Lyric Extraction from Songs")
        gr.Markdown(
            "Upload a song. The app separates it into **vocals** and **instrumental**, "
            "transcribes the vocals with Whisper, and scores the lyrics if you paste the "
            "correct text.\n\n"
            f"**Model:** `{MODEL_NAME}`"
        )

        with gr.Row():
            with gr.Column(scale=1):
                audio_input = gr.Audio(type="filepath", label="Upload song")
                gt_input = gr.Textbox(
                    lines=5,
                    label="Correct lyrics (optional, for WER/CER)",
                    placeholder="Paste the ground-truth lyrics here...",
                )
                separate_input = gr.Checkbox(value=True, label="Separate vocals / instrumental first")
                submit_btn = gr.Button("Start processing", variant="primary")

            with gr.Column(scale=2):
                log_output = gr.Textbox(label="Progress log", lines=8, interactive=False)
                transcript_output = gr.Textbox(label="Lyrics", lines=8, interactive=False)

        gr.Markdown("## Separated stems")
        with gr.Row():
            vocals_output = gr.Audio(label="Vocals")
            instrumental_output = gr.Audio(label="Instrumental (no vocals)")

        with gr.Row():
            original_waveform_output = gr.Image(label="Original waveform")
            vocal_waveform_output = gr.Image(label="Vocal waveform")

        scores_output = gr.Dataframe(
            label="Scores",
            headers=["WER (%)", "CER (%)", "Words", "Reference words"],
            column_widths=["20%", "20%", "15%", "20%"],
            interactive=False,
            wrap=True,
        )

        submit_btn.click(
            fn=process_song,
            inputs=[audio_input, gt_input, separate_input],
            outputs=[
                original_waveform_output,
                vocals_output,
                instrumental_output,
                vocal_waveform_output,
                transcript_output,
                scores_output,
                log_output,
            ],
        )
    return demo


if __name__ == "__main__":
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cleanup_outputs(max_age_hours=72)
    iface = build_ui()
    iface.queue(default_concurrency_limit=1, max_size=8)
    iface.launch()
