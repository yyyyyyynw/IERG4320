# Evaluation results

All numbers are produced by `experiments/evaluate_models.py`. WER is reported as
mean / median / length-weighted; the median matters because a few Whisper
repetition loops on a 10-word clip can add >1000 % WER on a single item.

## 1. Held-out synthetic singing — LAION SV1K test split (83 clips)

Every model transcribes the raw clip (no Demucs), so this isolates ASR quality.

| model | WER % (mean) | WER % (median) | WER % (len-weighted) | CER % | s/clip |
|---|---:|---:|---:|---:|---:|
| **Whisper small.en (shipped)** | **39.36** | **31.25** | **37.90** | 27.86 | 0.82 |
| Wav2Vec2 v2 (fine-tuned, 2.6 h) | 43.64 | 40.00 | 42.31 | **24.75** | 0.08 |
| Wav2Vec2 base-960h | 69.39 | 61.54 | 66.99 | 38.24 | 0.08 |
| Wav2Vec2 v1 (original 20-clip fine-tune) | 130.92 | 100.00 | 129.89 | 95.69 | 0.09 |

Fine-tuning improved the CTC model by 24.7 WER points (67.0 → 42.3) and its CER
beats Whisper, but Whisper still wins on WER.

## 2. Real pop songs — `my_custom_dataset` (20 clips)

Length-weighted WER, with and without Demucs separation.

| model | mix | + Demucs | CER % mix | CER % + Demucs |
|---|---:|---:|---:|---:|
| **Whisper small.en** | **27.61** | 32.52 | **17.53** | 19.52 |
| Wav2Vec2 base-960h | 87.12 | 76.07 | 55.79 | 45.16 |
| Wav2Vec2 v2 | 95.09 | 87.12 | 79.51 | 66.11 |
| Wav2Vec2 v1 | 100.61 | 104.29 | 94.04 | 89.85 |

## Findings

1. **Separation helps CTC models and hurts Whisper.** Removing the accompaniment
   buys Wav2Vec2 ~10 WER points but costs Whisper ~5: it is already robust to
   music and degrades on the unnatural residual. The app separates anyway,
   because the instrumental stem is a product requirement and can be disabled.
2. **Synthetic-only fine-tuning does not transfer to produced pop.** v2 wins on
   synthetic singing (42.3 % vs 67.0 %) yet loses to the plain base model on real
   songs (95.1 % vs 87.1 %). Autotune, reverb, ad-libs and stacked harmonies are
   absent from the training corpus. Adding separated real-song vocals is the
   obvious next step; it was skipped so the 20 clips stay a clean test set.
3. **v1 was broken by a vocabulary bug.** `facebook/wav2vec2-base-960h` has an
   uppercase A–Z vocab with `do_lower_case=False`, so lowercase lyrics became
   `<unk>` and the CTC model collapsed to blank output — hence 100 % WER even on
   its own training clips. `clean_for_vocab()` fixes it and is covered by
   `tests/test_core.py`.

## Reproduce

```bash
python experiments/prepare_singing_data.py --max-clips 900 --max-seconds 15
python experiments/finetune_asr.py --dataset_path data/singing/metadata.csv \
    --output_dir models/wav2vec2_singing --prepare_only
python experiments/finetune_asr.py --dataset_path data/singing/metadata.csv \
    --output_dir models/wav2vec2_singing --epochs 8 --batch_size 2 --grad_accum 4 --lr 3e-4
python experiments/finetune_asr.py --dataset_path data/singing/metadata.csv \
    --output_dir models/wav2vec2_singing --base_model models/wav2vec2_singing \
    --epochs 4 --batch_size 2 --grad_accum 4 --lr 1e-4
python experiments/evaluate_models.py --metadata data/singing/metadata.csv \
    --split_json models/wav2vec2_singing/split.json --split_name test --out results/final
python experiments/evaluate_models.py --metadata my_custom_dataset/metadata.csv --out results/real_mix
python experiments/evaluate_models.py --metadata my_custom_dataset/metadata.csv --out results/real_separated
```
