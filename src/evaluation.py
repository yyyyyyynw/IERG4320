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


_DIGITS = {
    "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
    "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine",
}
_DIGIT_RE = re.compile(r"\d")


def clean_for_vocab(text: str, tokenizer) -> str:
    """Map free text onto a CTC tokenizer's vocabulary before tokenisation.

    facebook/wav2vec2-base-960h has an UPPERCASE-only vocab and
    `do_lower_case=False`, so lowercase lyrics (and punctuation) silently become
    `<unk>`. That single bug is why the original v1 fine-tune was unusable: its
    labels were almost entirely `<unk>`, so the CTC model collapsed to emitting
    blanks. Digits are not in the vocab either, so they are spelled out.
    """
    text = normalize_text(text)
    text = _DIGIT_RE.sub(lambda m: f" {_DIGITS[m.group()]} ", text)
    text = " ".join(text.split())
    if not getattr(tokenizer, "do_lower_case", True):
        text = text.upper()
    return text
