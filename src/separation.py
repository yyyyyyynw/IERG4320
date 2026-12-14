"""Vocal separation with Demucs (subprocess wrapper)."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

_WINDOWS_BAD = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def _safe_stem(audio_path: Path) -> str:
    stem = audio_path.stem
    if os.name == "nt":
        stem = _WINDOWS_BAD.sub("_", stem)
    return stem or "audio"


def separate_vocals_demucs(
    audio_path: str,
    output_dir: str = "output",
    model_name: str = "htdemucs",
    device: str | None = None,
) -> str | None:
    """Separate the vocal stem of `audio_path` and return its path.

    Runs Demucs in a child process so its model is unloaded afterwards and does
    not compete with the ASR model for VRAM.
    """
    audio = Path(audio_path)
    if not audio.exists():
        print(f"Error: input audio not found: {audio}")
        return None

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Demucs names its output folder after the input stem; sanitise it so the
    # expected path is stable on Windows.
    stem = _safe_stem(audio)
    demucs_input = audio
    if stem != audio.stem:
        demucs_input = output_dir / f"_input{audio.suffix or '.wav'}"
        shutil.copy2(audio, demucs_input)

    command = [
        sys.executable, "-m", "demucs.separate",
        "-n", model_name,
        "--two-stems", "vocals",
        "-j", "1",
        "-o", str(output_dir),
    ]
    if device:
        command += ["-d", device]
    command.append(str(demucs_input))

    print("Starting vocal separation with Demucs ...")
    try:
        result = subprocess.run(command, check=True, capture_output=True, text=True)
        if result.stdout.strip():
            print(result.stdout)
    except subprocess.CalledProcessError as exc:
        print("An error occurred while running Demucs.")
        print(f"Command failed with exit code {exc.returncode}")
        print(f"Stderr:\n{exc.stderr}")
        return None
    except FileNotFoundError:
        print("Demucs is not installed. Run: pip install demucs")
        return None

    vocal_path = output_dir / model_name / demucs_input.stem / "vocals.wav"
    if not vocal_path.exists():
        # Fall back to the most recent vocals.wav Demucs produced.
        candidates = sorted(
            output_dir.rglob("vocals.wav"), key=lambda p: p.stat().st_mtime, reverse=True
        )
        if not candidates:
            print(f"Error: Demucs ran but no vocals.wav was found under {output_dir}")
            return None
        vocal_path = candidates[0]

    print(f"Vocal separation successful: {vocal_path}")
    return str(vocal_path)
