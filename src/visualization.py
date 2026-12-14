"""Plotting helpers. Uses the non-interactive Agg backend so the module is
safe to call from a multi-threaded Gradio server."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import librosa
import matplotlib.pyplot as plt


def plot_waveform(audio_path: str, output_path: str, title: str = "Audio Waveform") -> str | None:
    """Load an audio file, plot its waveform and save it as a PNG."""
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
    except Exception as exc:  # plotting must never kill the pipeline
        print(f"Could not generate waveform for {audio_path}: {exc}")
        plt.close("all")
        return None
