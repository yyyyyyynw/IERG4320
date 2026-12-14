| model | clips | WER % (mean) | WER % (median) | WER % (len-weighted) | CER % (mean) | s/clip |
|---|---:|---:|---:|---:|---:|---:|
| Whisper small.en (zero-shot) | 20 | 32.01 | 27.92 | 27.61 | 17.53 | 0.63 |
| Wav2Vec2 base-960h | 20 | 88.59 | 100.00 | 87.12 | 55.79 | 0.04 |
| Wav2Vec2 fine-tuned v2 (LAION singing) | 20 | 94.80 | 100.00 | 95.09 | 79.51 | 0.02 |
| Wav2Vec2 fine-tuned v1 (20 real clips) | 20 | 100.71 | 100.00 | 100.61 | 94.04 | 0.02 |