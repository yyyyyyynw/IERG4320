"""Evaluate Whisper against the Wav2Vec2 checkpoints on the merged dataset.

    python experiments/evaluate_models.py --metadata data/metadata.csv \
        --source synthetic --split test
    python experiments/evaluate_models.py --metadata data/metadata.csv --split eval

Outputs per-clip detail (evaluation.csv) and a summary table (summary.md).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.core import score_transcript  # noqa: E402
from src.transcription import WhisperTranscriber  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wav2vec2_backend import Wav2Vec2Transcriber  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODELS = {
    "whisper": ("Whisper small.en (zero-shot)", "whisper", "openai/whisper-small.en"),
    "base": ("Wav2Vec2 base-960h", "wav2vec2", "facebook/wav2vec2-base-960h"),
    "v1": ("Wav2Vec2 v1 (20 real clips)", "wav2vec2", str(PROJECT_ROOT / "models" / "my_finetuned_model")),
    "v2": ("Wav2Vec2 v2 (LAION singing)", "wav2vec2", str(PROJECT_ROOT / "models" / "wav2vec2_singing")),
}


def available() -> dict:
    out = {}
    for key, (label, backend, model) in MODELS.items():
        path = Path(model)
        if path.is_absolute() and not path.exists():
            continue
        out[key] = (label, backend, model)
    return out


def build(backend: str, model: str, device: str | None):
    if backend == "whisper":
        return WhisperTranscriber(model, device=device)
    return Wav2Vec2Transcriber(model, device=device)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--models", default="all")
    parser.add_argument("--split", default=None,
                        help="Comma-separated split values to keep, e.g. test or eval")
    parser.add_argument("--source", default=None,
                        help="Comma-separated sources to keep, e.g. synthetic or real")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out", default="results")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    metadata = Path(args.metadata).resolve()
    df = pd.read_csv(metadata)
    df["path"] = df["file_name"].apply(lambda name: str(metadata.parent / name))
    df = df[df["path"].apply(lambda p: Path(p).exists())].reset_index(drop=True)

    if args.split and "split" in df.columns:
        wanted = {s.strip() for s in args.split.split(",")}
        df = df[df.split.isin(wanted)].reset_index(drop=True)
    if args.source and "source" in df.columns:
        wanted = {s.strip() for s in args.source.split(",")}
        df = df[df.source.isin(wanted)].reset_index(drop=True)
    df = df[df["path"].apply(lambda p: Path(p).exists())].reset_index(drop=True)
    if args.limit:
        df = df.head(args.limit)
    print(f"Evaluating on {len(df)} clips")

    registry = available()
    keys = list(registry) if args.models == "all" else [k.strip() for k in args.models.split(",")]

    rows = []
    for key in keys:
        label, backend, model = registry[key]
        print(f"\n=== {label} ===")
        t = time.perf_counter()
        asr = build(backend, model, args.device)
        print(f"  model load: {time.perf_counter() - t:.1f}s")

        for i, row in df.iterrows():
            t = time.perf_counter()
            try:
                hyp = asr.transcribe(row["path"])
            except Exception as exc:
                print(f"  [{i + 1}/{len(df)}] FAILED {row['file_name']}: {exc}")
                continue
            elapsed = time.perf_counter() - t
            score = score_transcript(row["sentence"], hyp)
            rows.append({
                "model": key, "label": label, "file_name": row["file_name"],
                "wer": score["wer"], "cer": score["cer"],
                "ref_words": score["ref_words"], "hyp_words": score["hyp_words"],
                "seconds": round(elapsed, 2),
                "reference": row["sentence"], "hypothesis": hyp,
            })
            if (i + 1) % 20 == 0:
                partial = pd.DataFrame(rows)
                print(f"  [{i + 1}/{len(df)}] running mean WER = {partial.query('model == @key').wer.mean():.3f}")

    if not rows:
        raise SystemExit("No successful transcriptions.")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    detailed = pd.DataFrame(rows)
    detailed.to_csv(out_dir / "evaluation.csv", index=False, encoding="utf-8")

    summary = (
        detailed.groupby(["model", "label"])
        .apply(
            lambda g: pd.Series({
                "clips": len(g),
                "wer_mean": g.wer.mean(),
                "wer_median": g.wer.median(),
                "cer_mean": g.cer.mean(),
                "wer_weighted": (g.wer * g.ref_words).sum() / max(1, g.ref_words.sum()),
                "seconds_per_clip": g.seconds.mean(),
            }),
            include_groups=False,
        )
        .reset_index()
        .sort_values("wer_weighted")
    )
    summary.to_csv(out_dir / "summary.csv", index=False, encoding="utf-8")

    lines = [
        "| model | clips | WER % (mean) | WER % (median) | WER % (len-weighted) | CER % (mean) | s/clip |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in summary.iterrows():
        lines.append(
            f"| {r['label']} | {int(r['clips'])} | {r['wer_mean'] * 100:.2f} | "
            f"{r['wer_median'] * 100:.2f} | {r['wer_weighted'] * 100:.2f} | "
            f"{r['cer_mean'] * 100:.2f} | {r['seconds_per_clip']:.2f} |"
        )
    table = "\n".join(lines)
    (out_dir / "summary.md").write_text(table, encoding="utf-8")
    print("\n" + table)
    print(f"\nWritten to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
