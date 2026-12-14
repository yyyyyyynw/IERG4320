# IERG4320 Project: Lyric Extraction from Songs

A vocal-separation → lyrics-recognition pipeline, with a fine-tuned Wav2Vec2
singing ASR model and a side-by-side comparison against zero-shot baselines.

## Demo video

[`demo/1155213082Demo.mp4`](demo/1155213082Demo.mp4) — end-to-end walkthrough of the Gradio demo.

## What the pipeline does

```
song.mp3 ──► Demucs (htdemucs, 2-stem) ──► vocals.wav ──► ASR ──► lyrics
                                                │
                                                └─► WER / CER vs. reference
```

Every ASR backend chunks long audio into 28 s windows with 2 s overlap before
feeding the model. A full song would otherwise run a quadratic self-attention
over ~12k frames, which both exhausts VRAM and degrades accuracy.

## Models

| key | model | note |
|---|---|---|
| `whisper` | `openai/whisper-small.en` | zero-shot, internal LM, strongest baseline |
| `base` | `facebook/wav2vec2-base-960h` | original baseline (LibriSpeech, no LM) |
| `finetuned-v1` | `models/my_finetuned_model` | the original 20-clip fine-tune (kept for comparison) |
| `finetuned-v2` | `models/wav2vec2_singing` | **new**: fine-tuned on LAION Singing Voice 1K |

`models/` is git-ignored (weights are hundreds of MB). See *Reproducing* below.

## Results

### Held-out synthetic singing (LAION SV1K test split, 83 clips, raw audio)

| model | WER % (mean) | WER % (median) | WER % (len-weighted) | CER % | s/clip |
|---|---:|---:|---:|---:|---:|
| Whisper small.en (zero-shot) | 39.36 | 31.25 | 37.90 | 27.86 | 0.82 |
| **Wav2Vec2 v2 (fine-tuned on 2.9 h)** | 43.64 | 40.00 | 42.31 | **24.75** | **0.08** |
| Wav2Vec2 base-960h | 69.39 | 61.54 | 66.99 | 38.24 | 0.08 |
| Wav2Vec2 v1 (original 20-clip fine-tune) | 130.92 | 100.00 | 129.89 | 95.69 | 0.09 |

Fine-tuning cut WER from **67.0% → 42.3%** (−24.7 points) and CER from 38.2% → 24.8%,
at ~10× lower latency than Whisper. v2 also beats Whisper on CER, i.e. it gets more
characters right but is less good at word boundaries.

### Real pop songs (`my_custom_dataset`, 20 clips)

| model | WER % mix | WER % + Demucs | CER % mix | CER % + Demucs |
|---|---:|---:|---:|---:|
| Whisper small.en | **27.61** | 32.52 | **17.53** | 19.52 |
| Wav2Vec2 base-960h | 87.12 | 76.07 | 55.79 | 45.16 |
| Wav2Vec2 v2 | 95.09 | 87.12 | 79.51 | 66.11 |
| Wav2Vec2 v1 | 100.61 | 104.29 | 94.04 | 89.85 |

(Values are length-weighted WER.)

Two findings worth reporting:

1. **Demucs helps CTC models but hurts Whisper.** Removing accompaniment cuts
   Wav2Vec2 WER by ~10 points, but separation artifacts cost Whisper ~5 points —
   it is already robust to music and degrades on the unnatural residual.
2. **Synthetic-only fine-tuning does not transfer to produced pop.** v2 wins on
   synthetic singing (42% vs 67%) but loses to the plain base model on real songs
   (87% vs 95%). Autotune, reverb, ad-libs and layered harmonies are absent from
   the training corpus. Adding separated real-song vocals to the training set is
   the obvious next step; it was left out so the 20 real clips stay a clean test set.

### The bug that explains the old numbers

`facebook/wav2vec2-base-960h` ships an **uppercase A–Z vocabulary** with
`do_lower_case=False`. The original script tokenised mixed-case lyrics directly, so
almost every character became `<unk>`; the CTC model had nothing to learn and
collapsed to emitting blanks. That is why v1 scores 130% WER on held-out clips and
100% even on the 20 clips it was trained on. `clean_for_vocab()` now strips
punctuation, spells out digits and uppercases when the vocab requires it, and
`tests/test_core.py` guards the behaviour.

## Structure

```
main.py                      # CLI pipeline
app.py                       # Gradio web demo
finetune_asr.py              # fine-tune wav2vec2 with train/dev/test split
src/
  audio.py                   # loading, chunking, overlap-aware merging
  separation.py              # Demucs wrapper (subprocess)
  transcription.py           # Wav2Vec2 CTC + chunked inference
  whisper_transcriber.py     # Whisper backend
  evaluation.py              # text normalisation, WER + CER
  visualization.py           # waveform / WER plots (Agg backend)
  pipeline.py                # shared end-to-end orchestration
scripts/
  prepare_singing_data.py    # build a small singing corpus from LAION SV1K
  evaluate_models.py         # benchmark every model on a labelled CSV
my_custom_dataset/           # the original 20 real clips + metadata.csv
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

PyTorch with CUDA (Windows):

```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
```

`ffmpeg` must be on `PATH` for `.mp3` / `.m4a` input.

## Usage

```bash
# CLI - single model
python main.py song.mp3 --models whisper

# CLI - compare all available models, with reference lyrics
python main.py song.mp3 --models all --reference_text "the correct lyrics here"

# CLI - skip separation (faster, lower quality)
python main.py song.mp3 --models whisper --no-separate

# Web demo
python app.py
```

Outputs land in `output_cli/<run>/` / `output_webapp/<uuid>/` together with a
`result.json` containing transcripts, scores and timings.

## Reproducing the fine-tune

```bash
# 1. Build a ~3 h singing corpus (streams only the needed prefix of a shard)
python scripts/prepare_singing_data.py --max-clips 900 --max-seconds 15

# 2. Freeze the train/dev/test split (writes models/wav2vec2_singing/split.json)
python finetune_asr.py --dataset_path data/laion_singing/metadata.csv \
    --output_dir models/wav2vec2_singing --prepare_only

# 3. Fine-tune 8 epochs, then continue 4 epochs at a lower LR
python finetune_asr.py --dataset_path data/laion_singing/metadata.csv \
    --output_dir models/wav2vec2_singing --epochs 8 --batch_size 2 --grad_accum 4 --lr 3e-4
python finetune_asr.py --dataset_path data/laion_singing/metadata.csv \
    --output_dir models/wav2vec2_singing --base_model models/wav2vec2_singing \
    --epochs 4 --batch_size 2 --grad_accum 4 --lr 1e-4

# 4. Benchmark on the held-out test split
python scripts/evaluate_models.py --metadata data/laion_singing/metadata.csv \
    --split_json models/wav2vec2_singing/split.json --split_name test \
    --models all --out results/final
```

Training data: [LAION Singing Voice 1K](https://huggingface.co/datasets/laion/singing-voice-1k)
(146k synthetic English singing clips, CC-BY-4.0). Only a small prefix is used
for this course project. Training took ~55 min on a 6 GB RTX 3060 laptop
(batch 2 × grad-accum 4, frozen feature encoder, gradient checkpointing).

## Experimental protocol

- Clips are split 80/10/10 into train/dev/test **before** training; the test
  split is only touched once, for the final numbers in `results/final/summary.md`.
- WER is reported unweighted, median and length-weighted. The median is included
  because a handful of Whisper repetition loops on a 10-word clip can add >1000%
  WER on a single item and dominate a plain mean.
- CER is reported alongside WER because lyric lines are short and a single word
  substitution can swing WER wildly.
- Text normalisation lowercases, strips punctuation/bracketed tags, removes
  apostrophes (`I'm` == `im`) and spells out digits.
- Repetition loops are suppressed with `no_repeat_ngram_size=5`; without it
  Whisper's mean WER on this set was 120% instead of 39%.

The previous version of this project evaluated on the same 20 clips it was
fine-tuned on, used `warmup_steps=1000` over a 300-step run (so the learning rate
never left warmup), and tokenised lowercase lyrics against an uppercase-only
vocabulary. All three are fixed here.
