"""Export datasets as JSONL and build LLM prompt templates."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Iterable

__all__ = ["export_jsonl", "prompt_template", "read_jsonl", "dataset_digest"]


def export_jsonl(rows: Iterable[dict[str, Any]], path: str | Path) -> int:
    """Write records to a UTF-8 JSON Lines file, returning the count written."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with destination.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            count += 1
    return count


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def prompt_template(
    instruction: str,
    input_field: str = "input",
    output_field: str | None = None,
    system: str | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Build a mapper that turns a row into a chat-style training example."""

    def transform(row: dict[str, Any]) -> dict[str, Any]:
        user_prompt = instruction.replace("{{input}}", str(row.get(input_field, "")))
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user_prompt})
        record: dict[str, Any] = {"messages": messages}
        if output_field is not None:
            messages.append({"role": "assistant", "content": str(row.get(output_field, ""))})
            record["label_source"] = output_field
        return record

    return transform


def dataset_digest(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Summary statistics useful for sanity-checking an export."""
    records = list(rows)
    fields: dict[str, int] = {}
    for record in records:
        for key in record:
            fields[key] = fields.get(key, 0) + 1
    return {
        "records": len(records),
        "fields": fields,
        "empty": sum(1 for record in records if not record),
    }
