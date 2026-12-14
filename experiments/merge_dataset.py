"""One-off migration: merge my_custom_dataset + data/singing into data/.

Output layout:
    data/metadata.csv   file_name, sentence, source, split, duration
    data/real/          the 20 real pop clips (tracked in git)
    data/singing/clips/ 827 synthetic clips (git-ignored, regenerable)

The synthetic split is copied from models/wav2vec2_singing/split.json so the
numbers in results/RESULTS.md stay valid. Real clips are marked split="eval".
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(".")
DATA = ROOT / "data"
OLD_SINGING = DATA / "singing"
OLD_REAL = ROOT / "my_custom_dataset"
SPLIT_JSON = ROOT / "models" / "wav2vec2_singing" / "split.json"

FIELDS = ["file_name", "sentence", "source", "split", "duration"]


def hash_split(name: str) -> str:
    """Deterministic 80/10/10 fallback for clips with no recorded split."""
    bucket = int(hashlib.md5(name.encode()).hexdigest(), 16) % 100
    return "test" if bucket < 10 else ("dev" if bucket < 20 else "train")


def main() -> None:
    split = json.loads(SPLIT_JSON.read_text(encoding="utf-8"))
    by_name = {}
    for split_name, ids in split.items():
        for file_name in ids:
            by_name[file_name] = split_name

    rows = []

    singing_meta = OLD_SINGING / "metadata.csv"
    for row in csv.DictReader(open(singing_meta, encoding="utf-8")):
        name = Path(row["file_name"]).name
        rows.append({
            "file_name": f"singing/clips/{name}",
            "sentence": row["sentence"],
            "source": "synthetic",
            "split": by_name.get(f"clips/{name}", hash_split(name)),
            "duration": row.get("target_seconds", ""),
        })

    real_audio = OLD_REAL / "audio"
    for row in csv.DictReader(open(OLD_REAL / "metadata.csv", encoding="utf-8")):
        name = Path(row["file_name"]).name
        rows.append({
            "file_name": f"real/{name}",
            "sentence": row["sentence"],
            "source": "real",
            "split": "eval",
            "duration": "",
        })

    rows.sort(key=lambda r: (r["source"], r["file_name"]))
    with open(DATA / "metadata.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    (DATA / "real").mkdir(exist_ok=True)
    for wav in real_audio.glob("*.wav"):
        shutil.move(str(wav), DATA / "real" / wav.name)

    shutil.rmtree(OLD_REAL, ignore_errors=True)

    counts = {}
    for r in rows:
        counts[(r["source"], r["split"])] = counts.get((r["source"], r["split"]), 0) + 1
    print("rows:", len(rows))
    for key, value in sorted(counts.items()):
        print(f"  {key[0]:10s} {key[1]:6s} {value:4d}")


if __name__ == "__main__":
    main()
