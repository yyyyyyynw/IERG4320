# IERG4320 Project: Lyric Extraction from Songs

Vocal separation (Demucs) + speech recognition (Wav2Vec2) pipeline for extracting
lyrics from songs, with optional WER evaluation against ground-truth lyrics.

## Demo video

[`demo/1155213082Demo.mp4`](demo/1155213082Demo.mp4) — end-to-end walkthrough of the Gradio demo.

## Structure

```
main.py            # CLI pipeline
app.py             # Gradio web demo
finetune_asr.py    # Fine-tune wav2vec2 on my_custom_dataset
src/
  separation.py    # Demucs two-stem vocal separation
  transcription.py # Wav2Vec2 CTC transcription
  evaluation.py    # WER calculation (jiwer)
  visualization.py # Waveform / WER plots
my_custom_dataset/ # metadata.csv + audio clips
```

## Setup

```bash
pip install torch torchaudio transformers datasets librosa soundfile jiwer pandas matplotlib gradio demucs
```

`ffmpeg` must be on `PATH` to read `.mp3` / `.m4a` inputs.

## Usage

```bash
# CLI
python main.py my_custom_dataset/audio/clip_001.wav

# Web app (loads both models at startup)
python app.py

# Fine-tune (writes to ./models/my_finetuned_model)
python finetune_asr.py --dataset_path my_custom_dataset/metadata.csv --epochs 30 --batch_size 2
```

## Model weights

The fine-tuned checkpoint is **not** committed (each `model.safetensors` is ~360 MB,
above GitHub's 100 MB file limit). To run the fine-tuned branch of the demo, either:

1. fine-tune locally with the command above, or
2. upload the weights to Hugging Face Hub / Git LFS and update
   `FINETUNED_MODEL_PATH` in `main.py` and `app.py`.

The base model `facebook/wav2vec2-base-960h` is downloaded from Hugging Face on
first run, so an internet connection (or a local copy) is required.
