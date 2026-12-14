"""Vocal / instrumental separation with Demucs.

Demucs is run in a child process so its model is unloaded afterwards and does
not compete with the ASR model for VRAM.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

_WINDOWS_BAD = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


@dataclass
class Stems:
    vocals: str
    instrumental: str


def _safe_stem(audio_path: Path) -> str:
    stem = audio_path.stem
    if os.name == "nt":
        stem = _WINDOWS_BAD.sub("_", stem)
    return stem or "audio"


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

    print("Separating vocals and instrumental with Demucs ...")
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

    stem_dir = output_dir / model_name / demucs_input.stem
    vocals = stem_dir / "vocals.wav"
    instrumental = stem_dir / "no_vocals.wav"

    if not vocals.exists() or not instrumental.exists():
        print(f"Error: Demucs ran but expected stems were not found in {stem_dir}")
        return None

    # Demucs calls the accompaniment "no_vocals"; give it a friendlier name.
    friendly = stem_dir / "instrumental.wav"
    if not friendly.exists():
        os.replace(instrumental, friendly)
    else:
        instrumental.unlink(missing_ok=True)

    print(f"Stems ready: {vocals} | {friendly}")
    return Stems(vocals=str(vocals), instrumental=str(friendly))
