"""Fast unit tests for the parts that need no model weights.

Run with:  python -m pytest tests -q      (or)   python tests/test_core.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.core import clean_for_vocab, normalize_text, score_transcript  # noqa: E402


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
    assert abs(score_transcript("a b c d", "a b c x")["wer"] - 0.25) < 1e-9


def test_score_transcript_empty_hypothesis():
    assert score_transcript("a b c", "")["wer"] == 1.0


def test_clean_for_vocab_uppercases_for_uppercase_vocab():
    # The Wav2Vec2 960h checkpoint has an A-Z-only vocab; lowercase became <unk>.
    assert clean_for_vocab("I'm the one", _UpperTokenizer()) == "IM THE ONE"


def test_clean_for_vocab_spells_out_digits():
    assert clean_for_vocab("love you 3000", _UpperTokenizer()) == "LOVE YOU THREE ZERO ZERO ZERO"


def test_dataset_metadata_is_clean():
    """Every row of data/metadata.csv points at a real file, with no duplicates.

    Rows for the synthetic corpus are skipped when the (git-ignored) audio has
    not been downloaded in this checkout.
    """
    root = Path(__file__).resolve().parent.parent / "data"
    meta = root / "metadata.csv"
    if not meta.exists():
        return
    rows = list(csv.DictReader(open(meta, encoding="utf-8")))
    assert rows
    assert {"file_name", "sentence", "source", "split"} <= set(rows[0]), "missing columns"

    names = [r["file_name"] for r in rows]
    assert len(names) == len(set(names)), "duplicate rows in metadata.csv"
    assert {"synthetic", "real"} == {r["source"] for r in rows}

    missing = [r["file_name"] for r in rows if not (root / r["file_name"]).exists()]
    missing = [m for m in missing if not m.startswith("singing/") or (root / "singing" / "clips").exists()]
    assert not missing, f"{len(missing)} metadata rows have no audio, e.g. {missing[:3]}"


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
