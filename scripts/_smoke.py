import csv
import sys
import time

import librosa

sys.path.insert(0, ".")
from src.evaluation import score_transcript
from src.transcription import AudioTranscriber

meta = "data/laion_singing/metadata.csv"
rows = list(csv.DictReader(open(meta, encoding="utf-8")))[:5]

m = AudioTranscriber("facebook/wav2vec2-base-960h")
for r in rows:
    path = "data/laion_singing/" + r["file_name"]
    y, _ = librosa.load(path, sr=16000)
    t = time.time()
    hyp = m.transcribe_waveform(y)
    dt = time.time() - t
    s = score_transcript(r["sentence"], hyp)
    print("---", r["file_name"], f"{len(y) / 16000:.1f}s", f"{dt:.2f}s", f"WER={s['wer']:.2f}")
    print("REF:", r["sentence"])
    print("HYP:", hyp)
