"""CLI: ``python -m aidataprep data.jsonl --export clean.jsonl``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .export import dataset_digest, export_jsonl, prompt_template, read_jsonl
from .split import split_rows
from .text import dedupe_near, normalize_text, tokenize


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="aidataprep", description="prepare JSONL data for AI / ML workflows")
    parser.add_argument("input", help="input .jsonl file")
    parser.add_argument("--text-field", default="text")
    parser.add_argument("--output", help="write cleaned JSONL here")
    parser.add_argument("--prompt-field", default="text", help="field injected into {{input}} prompts")
    parser.add_argument("--instruction", default="Summarise: {{input}}")
    parser.add_argument("--split", action="store_true", help="also print train/val/test sizes")
    parser.add_argument("--dedupe", action="store_true", help="drop near-duplicate rows")
    args = parser.parse_args(argv)

    rows = read_jsonl(args.input)
    if args.dedupe:
        rows, dropped = dedupe_near(rows, text_field=args.text_field)
        print(f"dedupe: kept {len(rows)}, dropped {len(dropped)}")

    mapper = prompt_template(args.instruction, input_field=args.prompt_field)
    records = []
    for row in rows:
        record = dict(row)
        record[args.text_field] = normalize_text(str(row.get(args.text_field, "")))
        record["tokens"] = len(tokenize(record[args.text_field]))
        records.append(record | {"sample_prompt": mapper(record)["messages"]})

    digest = dataset_digest(records)
    print(json.dumps(digest, indent=2))
    if args.split:
        parts = split_rows(records)
        print(f"split sizes: train={len(parts.train)} validation={len(parts.validation)} test={len(parts.test)}")

    if args.output:
        written = export_jsonl(records, Path(args.output))
        print(f"wrote {written} records to {args.output}")
    return 0
