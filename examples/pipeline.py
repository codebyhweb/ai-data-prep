"""Prepare reviews.jsonl for fine-tuning: clean, dedupe, split and export."""

from __future__ import annotations

from pathlib import Path

from aidataprep import dedupe_near, export_jsonl, normalize_text, prompt_template, split_rows
from aidataprep.export import read_jsonl

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "data" / "reviews.jsonl"
DEST = ROOT / "examples" / "reviews.training.jsonl"


def main() -> None:
    rows = read_jsonl(SOURCE)
    for row in rows:
        row["text"] = normalize_text(row["text"])
    unique, dropped = dedupe_near(rows, text_field="text", threshold=0.8)
    print(f"cleaned {len(rows)} -> {len(unique)} unique rows ({len(dropped)} near-duplicates dropped)")

    mapper = prompt_template(
        "Classify the sentiment of this review: {{input}}",
        input_field="text",
        output_field="label",
        system="You are a helpful sentiment classifier.",
    )
    examples = [mapper(row) for row in unique]
    split = split_rows(examples, train=0.7, validation=0.15, test=0.15, seed=1)
    print(f"split: train={len(split.train)} validation={len(split.validation)} test={len(split.test)}")

    export_jsonl(split.train, DEST)
    print(f"wrote training split to {DEST}")
    print("first example:")
    import json

    print(json.dumps(split.train[0], indent=2))
    DEST.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
