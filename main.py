"""CLI: separate vocals from a song and transcribe lyrics with one or more ASR models.

Examples
--------
python main.py song.mp3 --models whisper
python main.py song.mp3 --models whisper,base --reference_text "the correct lyrics"
python main.py my_custom_dataset/audio/clip_001.wav --models all
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd

from src.pipeline import (DEFAULT_MODEL, MODEL_REGISTRY, PROJECT_ROOT,
                          available_models, run_pipeline)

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
    if "file_name" not in df.columns or "sentence" not in df.columns:
        print(f"Warning: {metadata_path} has no file_name/sentence columns.")
        return None

    metadata_dir = Path(metadata_path).resolve().parent
    df["_path"] = df["file_name"].apply(
        lambda name: os.path.normcase(str((metadata_dir / name).resolve()))
    )
    target = os.path.normcase(str(Path(audio_path).resolve()))
    entry = df[df["_path"] == target]
    if entry.empty:
        print(f"Warning: no ground truth found for {audio_path} in {metadata_path}.")
        return None
    return str(entry.iloc[0]["sentence"])


def parse_models(value: str) -> list[str]:
    if value.strip().lower() == "all":
        return list(available_models())
    requested = [m.strip() for m in value.split(",") if m.strip()]
    unknown = [m for m in requested if m not in MODEL_REGISTRY]
    if unknown:
        sys.exit(f"Unknown model(s): {', '.join(unknown)}. Available: {', '.join(MODEL_REGISTRY)}")
    return requested or [DEFAULT_MODEL]


def main() -> None:
    parser = argparse.ArgumentParser(description="Lyric extractor and evaluator CLI.")
    parser.add_argument("audio_path", help="Path to the input audio file.")
    parser.add_argument("--models", default=DEFAULT_MODEL,
                        help=f"Comma-separated model keys or 'all'. Keys: {', '.join(MODEL_REGISTRY)}")
    parser.add_argument("--metadata_path", default=None,
                        help="Optional metadata.csv used to look up ground-truth lyrics.")
    parser.add_argument("--reference_text", default=None,
                        help="Ground-truth lyrics; overrides the metadata lookup.")
    parser.add_argument("--output_dir", default=str(OUTPUT_DIR))
    parser.add_argument("--no-separate", action="store_true",
                        help="Skip Demucs and transcribe the original mix.")
    args = parser.parse_args()

    if not os.path.exists(args.audio_path):
        sys.exit(f"Error: audio file not found: {args.audio_path}")

    ground_truth = resolve_ground_truth(args.audio_path, args.metadata_path, args.reference_text)
    print(f"Ground truth: '{ground_truth}'" if ground_truth
          else "No ground truth available; WER/CER will be skipped.")

    models = parse_models(args.models)
    print(f"Models: {', '.join(models)}")

    result = run_pipeline(
        audio_path=args.audio_path,
        output_dir=args.output_dir,
        models=models,
        ground_truth=ground_truth,
        separate=not args.no_separate,
    )

    print("\n" + "=" * 60)
    for key, text in result["transcripts"].items():
        print(f"\n[{MODEL_REGISTRY[key]['label']}]\n{text}")

    if result["scores"]:
        print("\n" + "-" * 60)
        print(f"{'model':46s} {'WER':>7s} {'CER':>7s} {'words':>6s}")
        for key, score in result["scores"].items():
            print(
                f"{MODEL_REGISTRY[key]['label']:46s} "
                f"{score['wer']:6.2%} {score['cer']:6.2%} {score['hyp_words']:6d}"
            )

    print("\nTimings (s):")
    for name, seconds in result["timings"].items():
        print(f"  {name:28s} {seconds:8.1f}")

    result_path = Path(args.output_dir) / "result.json"
    serialisable = {k: v for k, v in result.items() if k != "log"}
    with open(result_path, "w", encoding="utf-8") as fh:
        json.dump(serialisable, fh, indent=2, ensure_ascii=False)
    print(f"\nOutputs written to: {Path(args.output_dir).resolve()}")


if __name__ == "__main__":
    main()
