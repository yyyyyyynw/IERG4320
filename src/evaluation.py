"""Text normalisation and error-rate metrics (WER + CER)."""

from __future__ import annotations

import re

import jiwer

_BRACKETS = re.compile(r"\[[^\]]*\]|\([^)]*\)")
_APOSTROPHES = re.compile(r"['\u2018\u2019\u02bc]")
_NON_WORD = re.compile(r"[^a-z0-9\s]")
_SPACES = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Lowercase, drop bracketed tags/punctuation and collapse whitespace.

    Apostrophes are deleted (not replaced by a space) so "I'm" and "im" compare
    equal, which is the usual convention when scoring ASR output.
    """
    if not text:
        return ""
    text = text.lower()
    text = _BRACKETS.sub(" ", text)
    text = _APOSTROPHES.sub("", text)
    text = _NON_WORD.sub(" ", text)
    return _SPACES.sub(" ", text).strip()


def score_transcript(reference: str, hypothesis: str) -> dict:
    """Return WER/CER plus basic word counts for one (reference, hypothesis) pair."""
    ref = normalize_text(reference)
    hyp = normalize_text(hypothesis)

    if not ref:
        wer = 0.0 if not hyp else 1.0
        return {"wer": wer, "cer": wer, "ref_words": 0, "hyp_words": len(hyp.split())}

    if not hyp:
        return {"wer": 1.0, "cer": 1.0, "ref_words": len(ref.split()), "hyp_words": 0}

    return {
        "wer": float(jiwer.wer(ref, hyp)),
        "cer": float(jiwer.cer(ref, hyp)),
        "ref_words": len(ref.split()),
        "hyp_words": len(hyp.split()),
    }


def calculate_wer(reference: str, hypothesis: str) -> float:
    """Backwards-compatible WER helper used by older scripts."""
    return score_transcript(reference, hypothesis)["wer"]


def calculate_cer(reference: str, hypothesis: str) -> float:
    return score_transcript(reference, hypothesis)["cer"]
