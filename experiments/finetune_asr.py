"""Fine-tune Wav2Vec2 for singing-voice lyrics recognition.

Differences from the original v1 script (which overfit 20 clips from one song):
  * real train/dev/test split, so WER is measured on unseen audio;
  * WER/CER computed every epoch and used for best-checkpoint selection;
  * a sane LR schedule (warmup_ratio instead of warmup_steps > total steps);
  * gradient accumulation + gradient checkpointing to fit a 6 GB GPU.

Example:
    python finetune_asr.py --dataset_path data/singing/metadata.csv \\
        --output_dir models/wav2vec2_singing --epochs 4 --batch_size 2 --grad_accum 4
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Union

import jiwer
import librosa
import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from transformers import (Trainer, TrainingArguments, Wav2Vec2ForCTC,
                          Wav2Vec2Processor, set_seed)

from src.core import clean_for_vocab, normalize_text
from src.transcription import TARGET_SR

BASE_MODEL_NAME = "facebook/wav2vec2-base-960h"


@dataclass
class DataCollatorForCTCWithPadding:
    processor: Wav2Vec2Processor
    padding: Union[bool, str] = True

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        input_features = [{"input_values": f["input_values"]} for f in features]
        label_features = [{"input_ids": f["labels"]} for f in features]

        batch = self.processor.feature_extractor.pad(
            input_features, padding=self.padding, return_tensors="pt"
        )
        labels_batch = self.processor.tokenizer.pad(
            label_features, padding=self.padding, return_tensors="pt"
        )

        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        batch["labels"] = labels
        return batch


_DIGITS = {
    "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
    "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine",
}
_DIGIT_RE = re.compile(r"\d")


def prepare_example(batch, processor: Wav2Vec2Processor) -> dict:
    speech, _ = librosa.load(batch["path"], sr=TARGET_SR)
    processed = processor(
        speech,
        sampling_rate=TARGET_SR,
        text=clean_for_vocab(batch["sentence"], processor.tokenizer),
        return_attention_mask=False,
    )
    return {
        "input_values": processed.input_values[0],
        "labels": processed.labels,
        "length": len(speech) / TARGET_SR,
    }


def make_compute_metrics(processor: Wav2Vec2Processor):
    state = {"printed": False}

    def compute_metrics(pred) -> dict:
        pred_ids = np.argmax(pred.predictions, axis=-1)
        pred_str = processor.batch_decode(pred_ids)

        labels = pred.label_ids.copy()
        labels[labels == -100] = processor.tokenizer.pad_token_id
        label_str = processor.batch_decode(labels, group_tokens=False)

        if not state["printed"] and label_str:
            # One decoded pair is enough to catch vocab mismatches (<unk> spam).
            print(f"\n  [sanity] ref: {label_str[0][:90]!r}")
            print(f"  [sanity] hyp: {pred_str[0][:90]!r}")
            state["printed"] = True

        pairs = [
            (normalize_text(ref), normalize_text(hyp))
            for ref, hyp in zip(label_str, pred_str)
            if normalize_text(ref)
        ]
        if not pairs:
            return {"wer": 1.0, "cer": 1.0}
        refs, hyps = zip(*pairs)
        return {
            "wer": float(jiwer.wer(list(refs), list(hyps))),
            "cer": float(jiwer.cer(list(refs), list(hyps))),
        }

    return compute_metrics


def make_training_args(**kwargs) -> TrainingArguments:
    """Build TrainingArguments for both transformers v4 (group_by_length) and v5
    (train_sampling_strategy)."""
    params = inspect.signature(TrainingArguments.__init__).parameters
    if "eval_strategy" not in params and "evaluation_strategy" in params:
        kwargs["evaluation_strategy"] = kwargs.pop("eval_strategy")
    if "train_sampling_strategy" in params:
        if kwargs.pop("group_by_length", False):
            kwargs["train_sampling_strategy"] = "group_by_length"
    return TrainingArguments(**kwargs)


def make_trainer(**kwargs) -> Trainer:
    params = inspect.signature(Trainer.__init__).parameters
    if "processing_class" not in params and "tokenizer" in params:
        kwargs["tokenizer"] = kwargs.pop("processing_class")
    return Trainer(**kwargs)


def split_frame(df: pd.DataFrame, seed: int, dev_ratio: float, test_ratio: float) -> pd.DataFrame:
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    n = len(df)
    n_test = max(1, int(round(n * test_ratio)))
    n_dev = max(1, int(round(n * dev_ratio)))
    df["split"] = "train"
    df.loc[: n_dev - 1, "split"] = "dev"
    df.loc[n_dev : n_dev + n_test - 1, "split"] = "test"
    return df


def main(args) -> None:
    set_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading metadata: {args.dataset_path}")
    df = pd.read_csv(args.dataset_path)
    dataset_dir = Path(args.dataset_path).resolve().parent
    df["path"] = df["file_name"].apply(lambda name: str(dataset_dir / name))
    df = df[df["path"].apply(os.path.exists)].reset_index(drop=True)

    # The merged dataset carries one row per clip with `source` and `split`.
    if "source" in df.columns:
        df = df[df.source == "synthetic"].reset_index(drop=True)
    if "split" not in df.columns:
        df = split_frame(df, args.seed, args.dev_ratio, args.test_ratio)
    if len(df) < 5:
        raise SystemExit(f"Only {len(df)} usable audio files found - need at least 5.")

    print(df["split"].value_counts().to_string())
    split_ids = {
        name: sorted(df.loc[df.split == name, "file_name"].tolist())
        for name in ("train", "dev", "test")
    }
    (output_dir / "split.json").write_text(json.dumps(split_ids, indent=2), encoding="utf-8")

    if args.prepare_only:
        for name, ids in split_ids.items():
            print(f"  {name}: {len(ids)}")
        return

    processor = Wav2Vec2Processor.from_pretrained(args.base_model)
    model = Wav2Vec2ForCTC.from_pretrained(
        args.base_model,
        ctc_loss_reduction="mean",
        pad_token_id=processor.tokenizer.pad_token_id,
        ctc_zero_infinity=True,
    )
    model.freeze_feature_encoder()

    def to_dataset(frame: pd.DataFrame) -> Dataset:
        ds = Dataset.from_dict({
            "path": frame["path"].tolist(),
            "sentence": frame["sentence"].tolist(),
        })
        ds = ds.map(lambda b: prepare_example(b, processor), num_proc=1, desc="preprocessing")
        before = len(ds)
        ds = ds.filter(
            lambda e: len(e["input_values"]) > TARGET_SR // 3
            and len(e["labels"]) > 1
            and len(e["labels"]) < max(2, len(e["input_values"]) // 320)
        )
        if len(ds) < before:
            print(f"  dropped {before - len(ds)} unusable examples")
        return ds

    train_ds = to_dataset(df[df.split == "train"])
    dev_ds = to_dataset(df[df.split == "dev"])
    test_ds = to_dataset(df[df.split == "test"])
    print(f"train={len(train_ds)} dev={len(dev_ds)} test={len(test_ds)}")

    collator = DataCollatorForCTCWithPadding(processor=processor, padding=True)

    # transformers v5 dropped warmup_ratio, so derive the step count ourselves:
    # 10% of the total optimiser steps.
    steps_per_epoch = max(1, -(-len(train_ds) // (args.batch_size * args.grad_accum)))
    total_steps = max(1, int(steps_per_epoch * args.epochs))
    warmup_steps = max(1, int(0.1 * total_steps))
    print(f"steps/epoch={steps_per_epoch} total_steps={total_steps} warmup_steps={warmup_steps}")

    training_args = make_training_args(
        output_dir=str(output_dir),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=max(1, args.batch_size),
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        warmup_steps=warmup_steps,
        weight_decay=0.005,
        logging_steps=20,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        fp16=torch.cuda.is_available(),
        gradient_checkpointing=True,
        group_by_length=True,
        dataloader_num_workers=0,
        report_to=[],
        seed=args.seed,
    )

    trainer = make_trainer(
        model=model,
        args=training_args,
        data_collator=collator,
        train_dataset=train_ds,
        eval_dataset=dev_ds,
        compute_metrics=make_compute_metrics(processor),
        processing_class=processor.feature_extractor,
    )

    print("\n=== training ===")
    trainer.train()

    print("\n=== test evaluation ===")
    test_metrics = trainer.evaluate(test_ds, metric_key_prefix="test")
    print(test_metrics)
    (output_dir / "test_metrics.json").write_text(
        json.dumps(test_metrics, indent=2), encoding="utf-8"
    )

    predictions = trainer.predict(test_ds)
    pred_ids = np.argmax(predictions.predictions, axis=-1)
    pred_str = processor.batch_decode(pred_ids)
    labels = predictions.label_ids.copy()
    labels[labels == -100] = processor.tokenizer.pad_token_id
    label_str = processor.batch_decode(labels, group_tokens=False)
    pd.DataFrame({"reference": label_str, "prediction": pred_str}).to_csv(
        output_dir / "test_predictions.csv", index=False, encoding="utf-8"
    )

    trainer.save_model(str(output_dir))
    processor.save_pretrained(str(output_dir))
    print(f"Model and processor saved to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune Wav2Vec2 for singing lyrics.")
    parser.add_argument("--dataset_path", required=True)
    parser.add_argument("--output_dir", default="models/wav2vec2_singing")
    parser.add_argument("--base_model", default=BASE_MODEL_NAME,
                        help="HF id or local checkpoint to start from (use for continued training)")
    parser.add_argument("--epochs", type=float, default=4)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--dev_ratio", type=float, default=0.1)
    parser.add_argument("--test_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prepare_only", action="store_true",
                        help="Only write split.json (used to freeze the split before training)")
    args = parser.parse_args()

    if torch.cuda.is_available():
        print(f"CUDA available: {torch.cuda.get_device_name(0)}")
    else:
        print("CUDA not available - training on CPU will be very slow.")

    main(args)
