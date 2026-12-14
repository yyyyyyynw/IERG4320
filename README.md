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

# 2. Fine-tune (train/dev/test split written to models/.../split.json)
python finetune_asr.py --dataset_path data/laion_singing/metadata.csv \
    --output_dir models/wav2vec2_singing --epochs 4 --batch_size 2 --grad_accum 4

# 3. Benchmark on held-out clips
python scripts/evaluate_models.py --metadata data/laion_singing/metadata.csv \
    --models all --limit 60
```

Training data: [LAION Singing Voice 1K](https://huggingface.co/datasets/laion/singing-voice-1k)
(146k synthetic English singing clips, CC-BY-4.0). Only a small prefix is used
for this course project.

## Experimental protocol

- Clips are split 80/10/10 into train/dev/test **before** training; the test
  split is only touched once, for the final numbers in `results/summary.md`.
- WER is reported both unweighted and length-weighted.
- CER is reported alongside WER because lyric lines are short and a single word
  substitution can swing WER wildly.
- Text normalisation lowercases, strips punctuation/bracketed tags and removes
  apostrophes, so `I'm` == `im`.

The previous version of this project evaluated on the same 20 clips it was
fine-tuned on, and used `warmup_steps=1000` over a 300-step run, so the learning
rate never left warmup. Both are fixed here.
