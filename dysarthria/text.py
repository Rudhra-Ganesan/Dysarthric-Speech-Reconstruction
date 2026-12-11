"""Text normalisation shared by training targets and WER scoring.

Every stage (training labels, hypotheses, references) goes through the same
`normalize` so WER differences reflect recognition, not punctuation or casing.
"""
from __future__ import annotations

import re
import unicodedata

_BRACKETS = re.compile(r"\[[^\]]*\]|\([^)]*\)|<[^>]*>")
_NON_WORD = re.compile(r"[^a-z0-9' ]+")
_SPACES = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Lowercase, drop annotations and punctuation (keep apostrophes), collapse spaces."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text).lower()
    text = text.replace("’", "'").replace("-", " ").replace("_", " ")
    text = _BRACKETS.sub(" ", text)
    text = _NON_WORD.sub(" ", text)
    words = [w.strip("'") for w in text.split()]
    return _SPACES.sub(" ", " ".join(w for w in words if w)).strip()


def clean_torgo_prompt(raw: str) -> str | None:
    """Return a usable transcript for a TORGO prompt, or None if it is not a word prompt.

    TORGO prompts include picture descriptions (a path to a .jpg), non-word
    tasks such as "[say Ah-P-Eee repeatedly]" and "xxx" placeholders. Those
    have no reference text that WER can be measured against, so they are dropped.
    """
    raw = (raw or "").strip()
    if not raw:
        return None
    low = raw.lower()
    if "/" in raw or "\\" in raw or low.endswith((".jpg", ".jpeg", ".png", ".bmp")):
        return None
    if "xxx" in low or low.startswith("[") and low.endswith("]"):
        return None
    text = normalize(raw)
    return text or None
