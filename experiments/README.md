# Experiments

Nothing here is needed to run the app — `main.py` and `app.py` use Whisper only.
These scripts exist so the Wav2Vec2 fine-tuning and the model comparison can be
reproduced and defended in the report.

## What is here

| file | purpose |
|---|---|
| `prepare_singing_data.py` | streams the needed prefix of LAION Singing Voice 1K shards into `data/singing/` |
| `consolidate_data.py` | one-off cleanup: drop missing/duplicate rows, delete clips no row references |
| `finetune_asr.py` | Wav2Vec2 CTC fine-tune with train/dev/test split, per-epoch WER |
| `wav2vec2_backend.py` | chunked CTC inference used for scoring |
| `evaluate_models.py` | benchmark Whisper vs base/v1/v2 on a labelled CSV |
| `make_demo_audio.py` | concatenate held-out clips into one long file for chunking demos |

## Reproduce

```bash
# 1. build ~2.6 h of singing data (only the shard prefix that is needed is downloaded)
python experiments/prepare_singing_data.py --max-clips 900 --max-seconds 15
python experiments/consolidate_data.py

# 2. freeze the split
python experiments/finetune_asr.py --dataset_path data/singing/metadata.csv \
    --output_dir models/wav2vec2_singing --prepare_only

# 3. fine-tune: 8 epochs at 3e-4, then 4 epochs at 1e-4
python experiments/finetune_asr.py --dataset_path data/singing/metadata.csv \
    --output_dir models/wav2vec2_singing --epochs 8 --batch_size 2 --grad_accum 4 --lr 3e-4
python experiments/finetune_asr.py --dataset_path data/singing/metadata.csv \
    --output_dir models/wav2vec2_singing --base_model models/wav2vec2_singing \
    --epochs 4 --batch_size 2 --grad_accum 4 --lr 1e-4

# 4. compare against Whisper and the base model
python experiments/evaluate_models.py --metadata data/singing/metadata.csv \
    --split_json models/wav2vec2_singing/split.json --split_name test --out results/final

# 5. real-song ablation, with and without separation
python experiments/evaluate_models.py --metadata my_custom_dataset/metadata.csv --out results/real_mix
```

Training took ~55 min on a 6 GB RTX 3060 laptop (batch 2 × grad-accum 4, frozen
feature encoder, gradient checkpointing, fp16).

## Disk footprint

Model weights are not in git. Locally only the final fine-tuned checkpoint is
kept (`models/wav2vec2_singing`, 360 MB); the broken v1 and the intermediate
`checkpoint-*` folders (which held ~1 GB of optimizer state each) were deleted —
retraining recreates them, and the numbers they produced are recorded in
`results/RESULTS.md`.

## Outcome

Fine-tuning cut synthetic-singing WER from 67.0 % to 42.3 % and CER from 38.2 %
to 24.8 % — but on real pop songs every Wav2Vec2 variant stays far behind
zero-shot Whisper (87–95 % vs 27.6 % WER). That is why the shipped app uses
Whisper and the fine-tune is kept only as an ablation.
