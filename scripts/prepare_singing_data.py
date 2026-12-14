"""Build a small singing-ASR dataset from LAION Singing Voice 1K.

The full dataset is ~365 GB spread over 128 WebDataset shards. We only need a
few hours, so this script *streams* a shard over HTTP and stops as soon as it
has enough clips - only the prefix that was actually needed is downloaded.

Dataset: https://huggingface.co/datasets/laion/singing-voice-1k (CC-BY-4.0)
Each item is `en_XXXXXXX.flac` + `en_XXXXXXX.json` with the sung lyrics in
`lyrics_raw`.

Example:
    python scripts/prepare_singing_data.py --max-clips 900 --max-seconds 15
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import tarfile
import urllib.request
from pathlib import Path

BASE_URL = "https://huggingface.co/datasets/laion/singing-voice-1k/resolve/main/data"

FIELDS = ["file_name", "sentence", "target_seconds", "genre", "gender", "description"]


def shard_url(shard: int) -> str:
    return f"{BASE_URL}/part-{shard:03d}.tar"


def is_usable(meta: dict, max_seconds: float) -> bool:
    seconds = float(meta.get("target_seconds") or 0)
    lyrics = (meta.get("lyrics_raw") or "").strip()
    return bool(lyrics) and 1 < seconds <= max_seconds and not meta.get("text_qa_flags")


def stream_shard(
    shard: int,
    out_dir: Path,
    writer: csv.DictWriter,
    max_clips: int,
    max_seconds: float,
    seen: set[str] | None = None,
) -> int:
    url = shard_url(shard)
    print(f"Streaming {url}")
    request = urllib.request.Request(url, headers={"User-Agent": "ierg4320-data-prep"})
    response = urllib.request.urlopen(request, timeout=180)
    stream = io.BufferedReader(response, buffer_size=1 << 20)

    written = 0
    audio_buffer: dict[str, bytes] = {}   # clip_id -> flac bytes
    meta_buffer: dict[str, dict] = {}     # clip_id -> metadata

    def flush(clip_id: str) -> bool:
        nonlocal written
        audio = audio_buffer.pop(clip_id, None)
        meta = meta_buffer.pop(clip_id, None)
        if audio is None or meta is None or not is_usable(meta, max_seconds):
            return False
        if seen is not None and f"clips/{clip_id}.flac" in seen:
            return False

        (out_dir / "clips" / f"{clip_id}.flac").write_bytes(audio)
        writer.writerow({
            "file_name": f"clips/{clip_id}.flac",
            "sentence": " ".join(meta["lyrics_raw"].split()),
            "target_seconds": meta.get("target_seconds", ""),
            "genre": meta.get("genre", ""),
            "gender": meta.get("gender", ""),
            "description": meta.get("description", ""),
        })
        written += 1
        if written % 25 == 0:
            print(f"  collected {written} clips ...")
        return True

    tf = tarfile.open(fileobj=stream, mode="r|")
    try:
        for member in tf:
            name = Path(member.name).name
            if name.endswith(".flac"):
                audio_buffer[name[:-5]] = tf.extractfile(member).read()
            elif name.endswith(".json"):
                meta = json.loads(tf.extractfile(member).read().decode("utf-8"))
                clip_id = meta.get("id") or Path(name).stem
                meta_buffer[clip_id] = meta
                flush(clip_id)
            else:
                continue

            if written >= max_clips:
                break
    finally:
        stream.close()
    return written


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/laion_singing")
    parser.add_argument("--max-clips", type=int, default=900)
    parser.add_argument("--max-seconds", type=float, default=15.0)
    parser.add_argument("--shards", default="0,1", help="Comma-separated shard indices")
    parser.add_argument("--append", action="store_true",
                        help="Append to the existing metadata.csv instead of overwriting it")
    args = parser.parse_args()

    out_dir = Path(args.out)
    (out_dir / "clips").mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "metadata.csv"

    seen: set[str] = set()
    if args.append and meta_path.exists():
        with open(meta_path, newline="", encoding="utf-8") as fh:
            seen = {row["file_name"] for row in csv.DictReader(fh)}
        print(f"Appending to existing metadata ({len(seen)} clips)")

    total = 0
    mode = "a" if args.append else "w"
    with open(meta_path, mode, newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        if mode == "w":
            writer.writeheader()
        for shard in [int(s) for s in args.shards.split(",") if s.strip()]:
            if total >= args.max_clips:
                break
            total += stream_shard(
                shard, out_dir, writer, args.max_clips - total, args.max_seconds, seen
            )

    print(f"\nAdded {total} clips to {out_dir}")
    print(f"Metadata: {meta_path}")


if __name__ == "__main__":
    main()
