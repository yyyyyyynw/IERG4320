"""Evaluate every registered model on a labelled set and write a comparison table.

Example:
    python scripts/evaluate_models.py --metadata data/laion_singing/metadata.csv --limit 60
    python scripts/evaluate_models.py --metadata my_custom_dataset/metadata.csv

Outputs:
    results/evaluation.csv   per-clip WER/CER for every model
    results/summary.csv      mean WER/CER per model
    results/summary.md       markdown table for the report
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation import score_transcript  # noqa: E402
from src.pipeline import MODEL_REGISTRY, available_models, build_transcriber  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", required=True, help="CSV with file_name + sentence")
    parser.add_argument("--models", default="all", help="Comma-separated keys or 'all'")
    parser.add_argument("--limit", type=int, default=0, help="Evaluate at most N clips (0 = all)")
    parser.add_argument("--split_json", default=None,
                        help="split.json written by finetune_asr.py; limits evaluation to one split")
    parser.add_argument("--split_name", default="test", choices=["train", "dev", "test"])
    parser.add_argument("--out", default="results")
    parser.add_argument("--separate", action="store_true",
                        help="Run Demucs first and transcribe the vocal stem (slower)")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    metadata = Path(args.metadata).resolve()
    df = pd.read_csv(metadata)
    df["path"] = df["file_name"].apply(lambda name: str(metadata.parent / name))
    df = df[df["path"].apply(lambda p: Path(p).exists())].reset_index(drop=True)

    if args.split_json:
        import json

        split = json.loads(Path(args.split_json).read_text(encoding="utf-8"))
        selected = set(split[args.split_name])
        df = df[df["file_name"].isin(selected)].reset_index(drop=True)
        print(f"Restricted to split '{args.split_name}': {len(df)} clips")

    if args.limit:
        df = df.head(args.limit)
    print(f"Evaluating on {len(df)} clips from {metadata}")

    registry = available_models()
    keys = list(registry) if args.models == "all" else [k.strip() for k in args.models.split(",")]
    unknown = [k for k in keys if k not in registry]
    if unknown:
        raise SystemExit(f"Unknown/unavailable models: {unknown}. Available: {list(registry)}")

    rows = []
    for key in keys:
        label = MODEL_REGISTRY[key]["label"]
        print(f"\n=== {label} ===")
        t = time.perf_counter()
        transcriber = build_transcriber(key, device=args.device)
        load_seconds = time.perf_counter() - t

        for i, row in df.iterrows():
            t = time.perf_counter()
            try:
                if args.separate:
                    from src.separation import separate_vocals_demucs

                    cache_dir = Path("cache/vocals") / Path(row["file_name"]).stem
                    cached = cache_dir / "htdemucs" / Path(row["file_name"]).stem / "vocals.wav"
                    if cached.exists():
                        audio = str(cached)
                    else:
                        audio = separate_vocals_demucs(row["path"], str(cache_dir)) or row["path"]
                else:
                    audio = row["path"]
                hyp = transcriber.transcribe(audio)
            except Exception as exc:
                print(f"  [{i + 1}/{len(df)}] FAILED {row['file_name']}: {exc}")
                continue
            elapsed = time.perf_counter() - t
            score = score_transcript(row["sentence"], hyp)
            rows.append({
                "model": key,
                "label": label,
                "file_name": row["file_name"],
                "wer": score["wer"],
                "cer": score["cer"],
                "ref_words": score["ref_words"],
                "hyp_words": score["hyp_words"],
                "seconds": round(elapsed, 2),
                "reference": row["sentence"],
                "hypothesis": hyp,
            })
            if (i + 1) % 10 == 0:
                print(f"  [{i + 1}/{len(df)}] running mean WER = {pd.DataFrame(rows).query('model == @key').wer.mean():.3f}")
        print(f"  model load time: {load_seconds:.1f}s")

    if not rows:
        raise SystemExit("No successful transcriptions - nothing to report.")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    detailed = pd.DataFrame(rows)
    detailed.to_csv(out_dir / "evaluation.csv", index=False, encoding="utf-8")

    # Length-weighted WER is the standard way to aggregate over clips. The
    # median is reported too: a handful of Whisper repetition loops can add
    # >1000% WER on a single 10-word clip and dominate a plain mean.
    summary = (
        detailed.groupby(["model", "label"])
        .apply(
            lambda g: pd.Series({
                "clips": len(g),
                "wer_mean": g.wer.mean(),
                "wer_median": g.wer.median(),
                "cer_mean": g.cer.mean(),
                "wer_weighted": (g.wer * g.ref_words).sum() / max(1, g.ref_words.sum()),
                "ref_words_total": g.ref_words.sum(),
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
