"""CLI: separate a song into vocals + instrumental and transcribe the lyrics.

    python main.py song.mp3
    python main.py song.mp3 --reference_text "the correct lyrics"
    python main.py song.mp3 --no-separate
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd

from src.core import MODEL_NAME, PROJECT_ROOT, run_pipeline

OUTPUT_DIR = PROJECT_ROOT / "output_cli"


def resolve_ground_truth(audio_path: str, metadata_path: str | None, reference_text: str | None) -> str | None:
    if reference_text:
        return reference_text

    if not metadata_path:
        default_metadata = PROJECT_ROOT / "my_custom_dataset" / "metadata.csv"
        metadata_path = str(default_metadata) if default_metadata.exists() else None
    if not metadata_path or not os.path.exists(metadata_path):
        return None

    df = pd.read_csv(metadata_path)
    metadata_dir = Path(metadata_path).resolve().parent
    df["_path"] = df["file_name"].apply(
        lambda name: os.path.normcase(str((metadata_dir / name).resolve()))
    )
    entry = df[df["_path"] == os.path.normcase(str(Path(audio_path).resolve()))]
    return str(entry.iloc[0]["sentence"]) if not entry.empty else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Separate a song and extract its lyrics.")
    parser.add_argument("audio_path", help="Path to the input audio file.")
    parser.add_argument("--reference_text", default=None,
                        help="Ground-truth lyrics; overrides the metadata lookup.")
    parser.add_argument("--metadata_path", default=None,
                        help="Optional metadata.csv used to look up ground-truth lyrics.")
    parser.add_argument("--output_dir", default=str(OUTPUT_DIR))
    parser.add_argument("--no-separate", action="store_true",
                        help="Skip Demucs and transcribe the original mix.")
    args = parser.parse_args()

    if not os.path.exists(args.audio_path):
        sys.exit(f"Error: audio file not found: {args.audio_path}")

    ground_truth = resolve_ground_truth(args.audio_path, args.metadata_path, args.reference_text)
    print(f"Ground truth: '{ground_truth}'" if ground_truth
          else "No ground truth available; WER/CER will be skipped.")

    result = run_pipeline(
        audio_path=args.audio_path,
        output_dir=args.output_dir,
        ground_truth=ground_truth,
        separate=not args.no_separate,
    )

    print("\n" + "=" * 60)
    print("LYRICS\n" + (result["transcript"] or "(nothing transcribed)"))
    if result["score"]:
        print(f"\nSCORE\n  WER: {result['score']['wer']:.2%}"
              f"\n  CER: {result['score']['cer']:.2%}"
              f"\n  words: {result['score']['hyp_words']} (reference {result['score']['ref_words']})")
    print(f"\nSTEMS\n  vocals:       {result['vocals_path'] or '-'}"
          f"\n  instrumental: {result['instrumental_path'] or '-'}")
    print("\nTIMINGS (s)")
    for name, seconds in result["timings"].items():
        print(f"  {name:22s} {seconds:7.1f}")

    with open(Path(args.output_dir) / "result.json", "w", encoding="utf-8") as fh:
        json.dump({k: v for k, v in result.items() if k != "log"}, fh, indent=2, ensure_ascii=False)
    print(f"\nOutputs written to: {Path(args.output_dir).resolve()}")


if __name__ == "__main__":
    main()
