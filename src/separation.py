"""Vocal / instrumental separation with Demucs.

Demucs runs in a child process so its model is unloaded afterwards and does not
compete with the ASR model for VRAM.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

_BAD_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


@dataclass
class Stems:
    vocals: str
    instrumental: str


def separate_stems(
    audio_path: str,
    output_dir: str = "output",
    model_name: str = "htdemucs",
    device: str | None = None,
) -> Stems | None:
    """Split `audio_path` into a vocal stem and an instrumental (accompaniment).

    Returns None when separation fails, so callers can fall back to the mix.
    """
    audio = Path(audio_path)
    if not audio.exists():
        print(f"Error: input audio not found: {audio}")
        return None

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Demucs names its output folder after the input stem; sanitise it so the
    # expected paths are stable on Windows.
    stem = _BAD_CHARS.sub("_", audio.stem) if os.name == "nt" else audio.stem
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

    print("Separating vocals and instrumental with Demucs ...")
    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        print(f"Demucs failed with exit code {exc.returncode}\n{exc.stderr}")
        return None
    except FileNotFoundError:
        print("Demucs is not installed. Run: pip install demucs")
        return None

    stem_dir = output_dir / model_name / demucs_input.stem
    vocals = stem_dir / "vocals.wav"
    accompaniment = stem_dir / "no_vocals.wav"
    if not vocals.exists() or not accompaniment.exists():
        print(f"Error: Demucs ran but expected stems were not found in {stem_dir}")
        return None

    # Demucs calls the accompaniment "no_vocals"; give it a friendlier name.
    instrumental = stem_dir / "instrumental.wav"
    os.replace(accompaniment, instrumental)
    print(f"Stems ready: {vocals} | {instrumental}")
    return Stems(vocals=str(vocals), instrumental=str(instrumental))
