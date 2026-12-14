| model | clips | WER % (mean) | WER % (median) | WER % (len-weighted) | CER % (mean) | s/clip |
|---|---:|---:|---:|---:|---:|---:|
| Whisper small.en (zero-shot) | 20 | 34.05 | 28.57 | 32.52 | 19.52 | 13.58 |
| Wav2Vec2 base-960h | 20 | 78.46 | 86.11 | 76.07 | 45.16 | 0.04 |
| Wav2Vec2 fine-tuned v2 (LAION singing) | 20 | 86.09 | 89.44 | 87.12 | 66.11 | 0.02 |
| Wav2Vec2 fine-tuned v1 (20 real clips) | 20 | 104.92 | 100.00 | 104.29 | 89.85 | 0.02 |