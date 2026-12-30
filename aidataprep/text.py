"""Text cleaning and near-duplicate helpers for ML training corpora."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from typing import Any, Iterable

__all__ = [
    "normalize_text",
    "tokenize",
    "classify_text",
    "dedupe_near",
    "hash_text",
    "cosine_jaccard",
]

_PUNCTUATION = re.compile(r"[^\w\s]", flags=re.UNICODE)
_USER_MENTION = re.compile(r"@\w+")
_URL = re.compile(r"https?://\S+|www\.\S+")
_WHITESPACE = re.compile(r"\s+")
_TOKEN = re.compile(r"[\w']+", flags=re.UNICODE)


def normalize_text(
    text: str,
    *,
    lowercase: bool = True,
    strip_punctuation: bool = False,
    fold_accents: bool = True,
    redact_mentions: bool = False,
    strip_urls: bool = False,
    collapse_space: bool = True,
) -> str:
    """Clean a text field using a handful of predictable, composable toggles."""
    if not isinstance(text, str):
        return ""
    result = text
    if strip_urls:
        result = _URL.sub(" ", result)
    if redact_mentions:
        result = _USER_MENTION.sub(" ", result)
    if fold_accents:
        result = "".join(
            ch for ch in unicodedata.normalize("NFKD", result) if not unicodedata.combining(ch)
        )
    if lowercase:
        result = result.lower()
    if strip_punctuation:
        result = _PUNCTUATION.sub(" ", result)
    if collapse_space:
        result = _WHITESPACE.sub(" ", result).strip()
    return result


def tokenize(text: str) -> list[str]:
    """Split text into lowercase word tokens."""
    return _TOKEN.findall(text.lower())


def classify_text(text: str) -> str:
    """Heuristically label text as ``url``, ``email``, ``empty`` or ``prose``."""
    cleaned = text.strip()
    if not cleaned:
        return "empty"
    lowered = cleaned.lower()
    if re.search(r"https?://|www\.", lowered):
        return "url"
    if re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", lowered):
        return "email"
    return "prose"


def hash_text(text: str, length: int = 12) -> str:
    """Stable fingerprint used for exact de-duplication."""
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:length]


def cosine_jaccard(a: str, b: str) -> float:
    """Token-set Jaccard similarity in ``[0, 1]``."""
    left, right = set(tokenize(a)), set(tokenize(b))
    if not left and not right:
        return 1.0
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def dedupe_near(records: Iterable[dict[str, Any]], text_field: str = "text", threshold: float = 0.9) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split records into ``(unique, near_duplicates)`` using Jaccard similarity."""
    unique: list[dict[str, Any]] = []
    duplicates: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    for record in records:
        text = str(record.get(text_field, ""))
        fingerprint = hash_text(text)
        if fingerprint in seen_hashes:
            duplicates.append(record)
            continue
        if any(cosine_jaccard(text, str(existing.get(text_field, ""))) >= threshold for existing in unique):
            duplicates.append(record)
            continue
        seen_hashes.add(fingerprint)
        unique.append(record)
    return unique, duplicates
