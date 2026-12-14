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


def plot_wer_comparison(results, output_path: str, title: str = "Model Performance (WER)") -> str:
    """Bar chart of WER per model.

    `results` is either a dict name -> wer or a list of (name, wer) pairs.
    """
    if isinstance(results, dict):
        items = list(results.items())
    elif isinstance(results, (list, tuple)) and results and isinstance(results[0], (list, tuple)):
        items = list(results)
    else:
        raise TypeError("results must be a dict or a list of (name, wer) pairs")

    names = [str(name) for name, _ in items]
    wers = [float(wer) * 100 for _, wer in items]

    fig, ax = plt.subplots(figsize=(max(6, 1.8 * len(names)), 5))
    colors = plt.cm.viridis([i / max(1, len(names) - 1) for i in range(len(names))])
    bars = ax.bar(names, wers, color=colors)
    ax.set_ylabel("Word Error Rate (%)")
    ax.set_title(title)
    top = max(wers) if wers else 0
    ax.set_ylim(0, top * 1.25 if top > 0 else 10)
    ax.tick_params(axis="x", labelrotation=12)

    for bar, value in zip(bars, wers):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(top, 1) * 0.02,
            f"{value:.2f}%",
            ha="center",
            va="bottom",
        )

    fig.tight_layout()
    fig.savefig(output_path, dpi=120)
    plt.close(fig)
    print(f"WER comparison plot saved to {output_path}")
    return output_path
