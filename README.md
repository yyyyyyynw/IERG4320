# IERG4320 Project: Lyric Extraction from Songs

Upload a song → get **vocals**, **instrumental (karaoke)** and the **lyrics**.

```
song.mp3 ──► Demucs (htdemucs, 2 stems) ──┬──► vocals.wav ──► Whisper ──► lyrics
                                          └──► instrumental.wav
                                                    │
                                         WER / CER vs. reference (optional)
```

## Report

- [`report/REPORT.md`](report/REPORT.md) — final report (tables, dataflow, screenshots)
- [`report/report.docx`](report/report.docx) — same report for submission

## Demo video

- [`demo/1155213082Demo.mp4`](demo/1155213082Demo.mp4) — recorded walkthrough (older UI)
- [`demo/walkthrough.gif`](demo/walkthrough.gif) — current UI: input → running → results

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
  core.py                   # text norm + WER/CER, waveform plot, pipeline
  separation.py             # Demucs -> vocals.wav + instrumental.wav
  transcription.py          # audio loading + Whisper backend
experiments/                # fine-tuning + benchmarking (not used by the app)
  finetune_asr.py           # Wav2Vec2 CTC fine-tune, train/dev/test split
  wav2vec2_backend.py       # chunked CTC inference
  evaluate_models.py        # benchmark Whisper vs Wav2Vec2 checkpoints
  prepare_singing_data.py   # build the singing corpus from LAION SV1K
  README.md                 # how to reproduce the experiments
data/
  metadata.csv              # one row per clip: file_name, sentence, source, split, duration
  real/                     # 20 real pop clips (tracked)
  singing/clips/            # 827 synthetic clips (git-ignored, regenerable)
results/RESULTS.md          # all benchmark tables
tests/test_core.py          # fast unit tests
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
python main.py data/real/clip_018.wav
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

One dataset, one manifest. `data/metadata.csv` has a row per clip with a
`source` and a `split` column, so the real clips sit next to the synthetic ones
without contaminating the benchmark:

| source | folder | clips | split | used for |
|---|---|---:|---|---|
| `synthetic` | `data/singing/clips/` | 827 (2.61 h) | train 661 / dev 83 / test 83 | Wav2Vec2 fine-tuning |
| `real` | `data/real/` | 20 | `eval` | real-song evaluation + demo |

Synthetic audio is CC-BY-4.0 ([LAION Singing Voice 1K](https://huggingface.co/datasets/laion/singing-voice-1k))
and git-ignored (~875 MB); the 20 real clips and the manifest are tracked.
Rebuild the synthetic half with:

```bash
python experiments/prepare_singing_data.py --max-clips 900 --max-seconds 15
```

The real clips are never used for training, so the real-song WER in
`results/RESULTS.md` is a held-out number.

## Results

Full tables and the reproduction commands live in [`results/RESULTS.md`](results/RESULTS.md).
Summary:

| dataset | Whisper small.en | Wav2Vec2 base | Wav2Vec2 v2 |
|---|---:|---:|---:|
| Held-out synthetic singing, WER | **37.9 %** | 67.0 % | 42.3 % |
| Held-out synthetic singing, CER | 27.9 % | 38.2 % | **24.8 %** |
| Real pop songs, WER (mix) | **27.6 %** | 87.1 % | 95.1 % |
| Real pop songs, WER (+ Demucs) | **32.5 %** | 76.1 % | 87.1 % |

Three findings:

1. **Demucs helps CTC models but hurts Whisper** (about 10 points better for
   Wav2Vec2, 5 points worse for Whisper). Whisper is already robust to music and
   loses accuracy on the unnatural residual. The app still separates first,
   because the instrumental stem is a product requirement — and it can be
   switched off.
2. **Synthetic-only fine-tuning does not transfer to produced pop.** v2 wins on
   synthetic singing (42 % vs 67 %) but loses to the plain base model on real
   songs (95 % vs 87 %). Autotune, reverb, ad-libs and stacked harmonies are
   absent from the training corpus.
3. **The old model was broken by a vocabulary bug.** `wav2vec2-base-960h` has an
   uppercase A–Z vocab with `do_lower_case=False`, so lowercase lyrics became
   `<unk>` and the CTC model collapsed to blank output. That is why v1 scores
   130 % WER on held-out clips and 100 % even on its own 20 training clips.
   `clean_for_vocab()` fixes it and `tests/test_core.py` guards it.

## Experimental protocol

- Clips are split 80/10/10 into train/dev/test **before** training; the test
  split is touched once, for the numbers in `results/RESULTS.md`.
- WER is reported unweighted, median and length-weighted (median because a few
  Whisper repetition loops on a 10-word clip can add >1000 % WER on one item).
- CER is reported alongside WER because lyric lines are short and one word
  substitution swings WER a lot.
- Text normalisation lowercases, strips punctuation/bracketed tags, removes
  apostrophes (`I'm` == `im`) and spells out digits.
- Repetition loops are suppressed with `no_repeat_ngram_size=5`; without it
  Whisper's mean WER on the synthetic set was 120 % instead of 39 %.
