"""Regenerate data/reviews.jsonl deterministically."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEST = ROOT / "data" / "reviews.jsonl"

ROWS = [
    {"id": 1, "text": "  Great product, fast delivery!  ", "label": "positive"},
    {"id": 2, "text": "Terrible experience, would not recommend.", "label": "negative"},
    {"id": 3, "text": "Great product, fast delivery!", "label": "positive"},
    {"id": 4, "text": "Works as described and arrived on time.", "label": "neutral"},
    {"id": 5, "text": "Item broke after one day.", "label": "negative"},
    {"id": 6, "text": "Works as described... arrived on time", "label": "neutral"},
    {"id": 7, "text": "Decent quality for the price.", "label": "neutral"},
    {"id": 8, "text": "Love it, will buy again!", "label": "positive"},
    {"id": 9, "text": "Support never replied to my ticket.", "label": "negative"},
    {"id": 10, "text": "Cafe ordering was smooth.", "label": "positive"},
]


def main() -> None:
    DEST.parent.mkdir(parents=True, exist_ok=True)
    with DEST.open("w", encoding="utf-8") as handle:
        for row in ROWS:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {DEST}")


if __name__ == "__main__":
    main()
