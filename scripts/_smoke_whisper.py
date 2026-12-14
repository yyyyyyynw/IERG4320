import sys
import traceback

import librosa

sys.path.insert(0, ".")
from src.evaluation import score_transcript
from src.whisper_transcriber import WhisperTranscriber

m = WhisperTranscriber("openai/whisper-small.en")
y, _ = librosa.load("data/laion_singing/clips/en_0015314.flac", sr=16000)
try:
    hyp = m.transcribe_waveform(y)
    print("HYP:", hyp)
except Exception:
    traceback.print_exc()
