# IERG4320 Final Report: Lyric Extraction from Songs

Name: YAU Ngan Wai  
Student ID: 1155213082

---

## 1. Objective

Extract lyrics from a song automatically.

Input: one audio file. Output: lyrics, vocal stem, instrumental stem.

If the correct lyrics are given, the system also reports WER and CER.

---

## 2. System design

![Figure 1](images/fig1_dataflow.png)

*Figure 1. Dataflow. Demucs splits the song into two stems. Whisper transcribes the vocal stem. Scores are computed only when a reference is provided.*

| Component | Choice | Role |
|---|---|---|
| Separation | Demucs `htdemucs`, 2 stems | vocals.wav + instrumental.wav |
| ASR | `openai/whisper-small.en` | lyrics from the vocal stem |
| Metrics | `jiwer` | WER, CER |
| Interface | Gradio + CLI | demo and batch use |

The app is one pipeline (`src/core.py`) shared by both interfaces.

---

## 3. Data

One manifest: `data/metadata.csv`. Each row has `file_name`, `sentence`, `source`, `split`.

| source | clips | duration | split | used for |
|---|---:|---:|---|---|
| synthetic | 827 | 2.61 h | train 661 / dev 83 / test 83 | fine-tuning experiment |
| real | 20 | 12 MB | `eval` | real-song evaluation and demo |

Synthetic clips come from LAION Singing Voice 1K (CC-BY-4.0).

The 20 real clips are never used for training. They stay a held-out test set.

---

## 4. Model selection

Four candidates were compared on both test sets.

| model | synthetic WER | real-song WER |
|---|---:|---:|
| **Whisper small.en** | **39.4 %** | **27.6 %** |
| Wav2Vec2 v2 (fine-tuned) | 43.6 % | 95.1 % |
| Wav2Vec2 base-960h | 69.4 % | 87.1 % |
| Wav2Vec2 v1 (original) | 130.9 % | 100.6 % |

![Figure 2](images/fig2_results.png)

*Figure 2. WER by model and test set.*

Whisper wins on both sets. It is also the only model with a language model.

So the app uses Whisper only. The other models stay in `experiments/`.

---

## 5. Implementation

- Long audio: Whisper chunks at 30 s with 5 s stride. A full song never enters the model at once.
- Repetition loops: `no_repeat_ngram_size=5`. Without it, mean WER was 120 % instead of 39 %.
- Text normalisation: lowercase, remove punctuation and apostrophes, spell out digits.
- Both stems are saved as `vocals.wav` and `instrumental.wav`.
- Output folder: waveform PNGs, `result.json`, both stems.
- Request folder uses a UUID, so two users never overwrite each other.
- Code size: 3 modules, about 290 lines for the app.

---

## 6. Results

### 6.1 Held-out synthetic singing (83 clips)

| model | WER % mean | WER % median | CER % | s/clip |
|---|---:|---:|---:|---:|
| **Whisper small.en** | **39.36** | **31.25** | 27.86 | 0.82 |
| Wav2Vec2 v2 (fine-tuned) | 43.64 | 40.00 | **24.75** | 0.08 |
| Wav2Vec2 base-960h | 69.39 | 61.54 | 38.24 | 0.08 |

Fine-tuning cut WER from 67.0 % to 42.3 %. CER dropped from 38.2 % to 24.8 %.

### 6.2 Real pop songs (20 clips, length-weighted WER)

| model | mix | + Demucs |
|---|---:|---:|
| **Whisper small.en** | **27.61** | 32.52 |
| Wav2Vec2 base-960h | 87.12 | 76.07 |
| Wav2Vec2 v2 | 95.09 | 87.12 |

### 6.3 Web demo

![Figure 3](images/fig3_web_input.jpeg)

*Figure 3. Input: song uploaded, reference lyrics entered, separation enabled.*

![Figure 4](images/fig4_web_running.jpeg)

*Figure 4. Running: separation and transcription in progress.*

![Figure 5](images/fig5_web_results.jpeg)

*Figure 5. Results: lyrics, WER/CER, vocal and instrumental stems, waveforms.*

### 6.4 Command line

![Figure 6](images/fig6_cli.jpeg)

*Figure 6. CLI run. Both stems and scores are written to the output folder.*

---

## 7. Findings

1. **Separation helps Wav2Vec2, hurts Whisper.** Wav2Vec2 improves by about 10 WER points. Whisper gets worse by about 5, because it is already robust to music and reacts badly to separation artifacts.
2. **Synthetic fine-tuning does not transfer.** v2 wins on synthetic singing (42 % vs 67 %) but loses on real songs (95 % vs 87 %). Real recordings have autotune, reverb and layered harmony that the synthetic corpus lacks.
3. **The old model was broken.** `wav2vec2-base-960h` has an uppercase A-Z vocabulary. Mixed-case lyrics became `<unk>`, so the CTC model collapsed to blank output. That explains 100 % WER on its own training clips.

---

## 8. Reproducibility

![Figure 7](images/fig7_tests.jpeg)

*Figure 7. Unit tests and the tracked file list.*

```bash
python -m venv .venv && pip install -r requirements.txt
python main.py data/real/clip_018.wav      # CLI
python app.py                              # web demo, port 7860
python tests/test_core.py                  # 9 tests
python experiments/prepare_singing_data.py --max-clips 900 --max-seconds 15
python experiments/finetune_asr.py --dataset_path data/metadata.csv --epochs 8 --batch_size 2 --grad_accum 4
```

---

## 9. Conclusion

A working lyric extraction system was built.

Whisper reaches 27.6 % WER on real pop songs and 39.4 % on unseen synthetic singing.

The system also returns a clean instrumental track, which the original version discarded.

The main limitation is real-world transfer of the fine-tuned model. Adding separated real-song vocals to the training set is the next step.
