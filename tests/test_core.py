"""Fast unit tests for the parts that need no model weights.

Run with:  python -m pytest tests -q      (or)   python tests/test_core.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation import clean_for_vocab, normalize_text, score_transcript  # noqa: E402


class _UpperTokenizer:
    do_lower_case = False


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


def test_clean_for_vocab_uppercases_for_uppercase_vocab():
    # The Wav2Vec2 960h checkpoint has an A-Z-only vocab; lowercase became <unk>.
    assert clean_for_vocab("I'm the one", _UpperTokenizer()) == "IM THE ONE"


def test_clean_for_vocab_spells_out_digits():
    assert clean_for_vocab("love you 3000", _UpperTokenizer()) == "LOVE YOU THREE ZERO ZERO ZERO"


def test_dataset_metadata_is_clean():
    """Every row of the consolidated training metadata points at a real file."""
    import csv

    root = Path(__file__).resolve().parent.parent / "data" / "singing"
    meta = root / "metadata.csv"
    if not meta.exists():
        return  # dataset not downloaded in this checkout
    rows = list(csv.DictReader(open(meta, encoding="utf-8")))
    assert rows
    missing = [r["file_name"] for r in rows if not (root / r["file_name"]).exists()]
    assert not missing, f"{len(missing)} metadata rows have no audio, e.g. {missing[:3]}"
    names = [r["file_name"] for r in rows]
    assert len(names) == len(set(names)), "duplicate rows in metadata.csv"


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
