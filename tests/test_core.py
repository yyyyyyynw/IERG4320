"""Fast unit tests for the parts that need no model weights.

Run with:  python -m pytest tests -q      (or)   python tests/test_core.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.audio import TARGET_SR, chunk_audio, chunk_windows  # noqa: E402
from src.evaluation import clean_for_vocab, normalize_text, score_transcript  # noqa: E402


class _UpperTokenizer:
    do_lower_case = False


def test_clean_for_vocab_uppercases_for_uppercase_vocab():
    # The 960h checkpoint has an A-Z-only vocab; lowercase text became <unk>.
    assert clean_for_vocab("I'm the one", _UpperTokenizer()) == "IM THE ONE"


def test_clean_for_vocab_spells_out_digits():
    assert clean_for_vocab("love you 3000", _UpperTokenizer()) == "LOVE YOU THREE ZERO ZERO ZERO"


def test_normalize_text_handles_apostrophes():
    assert normalize_text("I'm the one, you've chosen!") == "im the one youve chosen"


def test_normalize_text_drops_bracketed_tags():
    assert normalize_text("[Chorus] Hello (x2)") == "hello"


def test_normalize_text_keeps_digits():
    assert normalize_text("I Love You 3000") == "i love you 3000"


def test_score_transcript_perfect_match():
    score = score_transcript("Bullet to the heart", "bullet to the heart.")
    assert score["wer"] == 0.0 and score["cer"] == 0.0


def test_score_transcript_one_word_wrong():
    score = score_transcript("a b c d", "a b c x")
    assert abs(score["wer"] - 0.25) < 1e-9


def test_score_transcript_empty_hypothesis():
    assert score_transcript("a b c", "")["wer"] == 1.0


def test_chunk_audio_short_signal_is_single_chunk():
    y = np.zeros(TARGET_SR * 10, dtype=np.float32)
    assert len(chunk_audio(y, chunk_seconds=28)) == 1


def test_chunk_audio_covers_long_signal():
    y = np.zeros(TARGET_SR * 100, dtype=np.float32)
    chunks = chunk_audio(y, chunk_seconds=28, overlap_seconds=2)
    assert len(chunks) == 4
    assert all(len(c) <= 28 * TARGET_SR for c in chunks)


def test_chunk_audio_rejects_bad_overlap():
    y = np.zeros(10, dtype=np.float32)
    try:
        chunk_audio(y, chunk_seconds=10, overlap_seconds=10)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_chunk_windows_offsets_are_monotonic_and_cover_end():
    y = np.arange(TARGET_SR * 100, dtype=np.float32)
    windows = list(chunk_windows(y, TARGET_SR, 28, 2))
    starts = [w[0] for w in windows]
    assert starts == sorted(starts)
    assert windows[0][0] == 0
    assert windows[-1][1] == len(y)
    # consecutive windows must overlap by exactly 2 s
    for (_, end, _), (next_start, _, _) in zip(windows, windows[1:]):
        assert end - next_start == 2 * TARGET_SR


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as exc:
                failures += 1
                print(f"FAIL {name}: {exc}")
    sys.exit(1 if failures else 0)
