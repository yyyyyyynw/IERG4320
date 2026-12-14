"""Build one long (~2 min) demo audio file from several held-out clips.

Used to show that the pipeline chunks long audio instead of feeding a whole
song to Wav2Vec2 at once.

    python scripts/make_demo_audio.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

sys.path.insert(0, ".")

from src.evaluation import normalize_text  # noqa: E402

META = "data/laion_singing/metadata.csv"
SPLIT = "models/wav2vec2_singing/split.json"
OUT = "data/demo_long.wav"
GROUP = "data/demo_long_groundtruth.txt"


def main() -> None:
    import pandas as pd

    df = pd.read_csv(META)
    df["path"] = df.file_name.apply(lambda n: str(Path(META).parent / n))
    df = df[df.path.apply(lambda p: Path(p).exists())]

    test_ids = set(json.loads(Path(SPLIT).read_text(encoding="utf-8"))["test"])
    pool = df[df.file_name.isin(test_ids)].head(10)

    gap = np.zeros(int(0.4 * 16000), dtype=np.float32)
    chunks, lines = [], []
    for _, row in pool.iterrows():
        y, _ = librosa.load(row.path, sr=16000)
        chunks.append(y)
        chunks.append(gap)
        lines.append(row.sentence.strip())

    audio = np.concatenate(chunks).astype(np.float32)
    sf.write(OUT, audio, 16000, subtype="PCM_16")

    ground_truth = " ".join(lines)
    Path(GROUP).write_text(ground_truth, encoding="utf-8")

    print(f"wrote {OUT}: {len(audio) / 16000:.1f} s, {len(pool)} clips")
    print(f"ground truth ({len(normalize_text(ground_truth).split())} words) -> {GROUP}")


if __name__ == "__main__":
    main()
