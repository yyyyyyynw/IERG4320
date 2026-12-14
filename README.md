# IERG4320 Project: Lyric Extraction from Songs

Upload a song → get **vocals**, **instrumental (karaoke)** and the **lyrics**.

```
song.mp3 ──► Demucs (htdemucs, 2 stems) ──┬──► vocals.wav ──► Whisper ──► lyrics
                                          └──► instrumental.wav
                                                    │
                                         WER / CER vs. reference (optional)
```

## Demo video

[`demo/1155213082Demo.mp4`](demo/1155213082Demo.mp4) — end-to-end walkthrough of the Gradio demo.

## Model

**`openai/whisper-small.en` — the only model in the app.** It was picked after
benchmarking four candidates; it is the most accurate on both test sets:

| dataset | Whisper small.en | Wav2Vec2 base-960h | Wav2Vec2 fine-tuned v2 |
|---|---:|---:|---:|
| Real pop songs (20 clips) | **27.6 % WER** | 87.1 % | 95.1 % |
| Held-out synthetic singing (83 clips) | **37.9 % WER** | 67.0 % | 42.3 % |

Whisper also ships an internal language model, which matters for lyrics: the CTC
baselines get characters roughly right but lose word boundaries
(`NOTURNS TO MOISTURE` → WER inflated). The Wav2Vec2 fine-tuning experiment is
kept in [`experiments/`](experiments/README.md) for the report, not used at runtime.

## Structure

```
main.py                     # CLI: song in, lyrics + stems out
app.py                      # Gradio web demo
src/
  audio.py                  # 16 kHz mono loading
  separation.py             # Demucs → vocals.wav + instrumental.wav
  transcription.py          # Whisper backend
  evaluation.py             # text normalisation, WER + CER
  visualization.py          # waveform plots (Agg backend)
  pipeline.py               # shared end-to-end orchestration
experiments/                # fine-tuning + benchmarking (not used by the app)
  finetune_asr.py           # Wav2Vec2 CTC fine-tune, train/dev/test split
  wav2vec2_backend.py       # chunked CTC inference
  evaluate_models.py        # benchmark Whisper vs Wav2Vec2 checkpoints
  prepare_singing_data.py   # build the singing corpus from LAION SV1K
  consolidate_data.py       # clean metadata / drop orphan clips
  make_demo_audio.py        # build a long demo file for chunking demos
data/singing/               # training corpus (827 clips, 2.61 h) — not in git
my_custom_dataset/          # 20 real pop clips + metadata.csv (eval set)
tests/test_core.py          # fast unit tests
results/                    # benchmark summaries per experiment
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
# CLI — writes lyrics, vocals.wav, instrumental.wav and result.json
python main.py song.mp3
python main.py song.mp3 --reference_text "the correct lyrics here"
python main.py my_custom_dataset/audio/clip_018.wav
python main.py song.mp3 --no-separate        # skip Demucs (faster, lower quality)

# Web demo — http://127.0.0.1:7860
python app.py
```

Outputs land in `output_cli/` (CLI) or `output_webapp/<uuid>/` (web) and contain
`1_original_waveform.png`, `2_vocal_waveform.png`, `htdemucs/<name>/vocals.wav`,
`htdemucs/<name>/instrumental.wav` and `result.json`.

Long audio is handled by Whisper's own 30 s chunking with 5 s stride, so a
full-length song never goes through the model in one piece.

## Data

| folder | contents | used for |
|---|---|---|
| `data/singing/` | 827 clips, 2.61 h, synthetic English singing with lyrics, CC-BY-4.0 ([LAION Singing Voice 1K](https://huggingface.co/datasets/laion/singing-voice-1k)) | Wav2Vec2 fine-tuning experiment |
| `my_custom_dataset/` | 20 real pop clips + `metadata.csv` | real-song evaluation / demo |

`data/` is git-ignored (~700 MB). Rebuild it with:

```bash
python experiments/prepare_singing_data.py --max-clips 900 --max-seconds 15
python experiments/consolidate_data.py
```

## Results

### Held-out synthetic singing (83 clips)

| model | WER % (mean) | WER % (median) | CER % | s/clip |
|---|---:|---:|---:|---:|
| **Whisper small.en (chosen)** | **39.36** | **31.25** | 27.86 | 0.82 |
| Wav2Vec2 v2 (fine-tuned, 2.9 h) | 43.64 | 40.00 | **24.75** | 0.08 |
| Wav2Vec2 base-960h | 69.39 | 61.54 | 38.24 | 0.08 |
| Wav2Vec2 v1 (original 20-clip fine-tune) | 130.92 | 100.00 | 95.69 | 0.09 |

### Real pop songs (20 clips, length-weighted WER)

| model | mix | + Demucs |
|---|---:|---:|
| **Whisper small.en** | **27.6** | 32.5 |
| Wav2Vec2 base-960h | 87.1 | 76.1 |
| Wav2Vec2 v2 | 95.1 | 87.1 |
| Wav2Vec2 v1 | 100.6 | 104.3 |

Two findings worth reporting:

1. **Demucs helps CTC models but hurts Whisper** (−10 points for Wav2Vec2,
   +5 for Whisper). Whisper is already robust to music and loses accuracy on the
   unnatural residual. The app still separates first, because the instrumental
   stem is a product requirement and because users can disable it.
2. **Synthetic-only fine-tuning does not transfer to produced pop** (v2 95 % vs
   base 87 % on real songs, despite winning 42 % vs 67 % on synthetic singing).

## The bug that explains the old numbers

`facebook/wav2vec2-base-960h` ships an **uppercase A–Z vocabulary** with
`do_lower_case=False`. The original script tokenised mixed-case lyrics directly,
so almost every character became `<unk>`; the CTC model had nothing to learn and
collapsed to emitting blanks. That is why v1 scores 130 % WER on held-out clips
and 100 % even on the 20 clips it was trained on. `clean_for_vocab()` now strips
punctuation, spells out digits and uppercases when the vocab requires it, and
`tests/test_core.py` guards the behaviour.

## Experimental protocol

- Clips are split 80/10/10 into train/dev/test **before** training; the test
  split is touched once, for the numbers in `results/`.
- WER is reported unweighted, median and length-weighted (median because a few
  Whisper repetition loops on a 10-word clip can add >1000 % WER on one item).
- CER is reported alongside WER because lyric lines are short and one word
  substitution swings WER a lot.
- Text normalisation lowercases, strips punctuation/bracketed tags, removes
  apostrophes (`I'm` == `im`) and spells out digits.
- Repetition loops are suppressed with `no_repeat_ngram_size=5`; without it
  Whisper's mean WER on the synthetic set was 120 % instead of 39 %.
