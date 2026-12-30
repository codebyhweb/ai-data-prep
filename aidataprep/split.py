"""Deterministic train / validation / test splitting with stratification."""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Any, Iterable

__all__ = ["DatasetSplit", "split_rows", "split_by_label"]


@dataclass
class DatasetSplit:
    train: list[dict[str, Any]]
    validation: list[dict[str, Any]]
    test: list[dict[str, Any]]

    @property
    def sizes(self) -> tuple[int, int, int]:
        return len(self.train), len(self.validation), len(self.test)

    def as_dict(self) -> dict[str, list[dict[str, Any]]]:
        return {"train": self.train, "validation": self.validation, "test": self.test}

    def fractions(self, total: int | None = None) -> dict[str, float]:
        total = total if total is not None else sum(self.sizes)
        if total == 0:
            return {"train": 0.0, "validation": 0.0, "test": 0.0}
        return {name: count / total for name, count in zip(("train", "validation", "test"), self.sizes)}


def _stable_key(record: dict[str, Any], seed: int) -> str:
    payload = "".join(f"{k}={record[k]}" for k in sorted(record)) + f"|{seed}"
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def split_rows(
    rows: Iterable[dict[str, Any]],
    *,
    train: float = 0.8,
    validation: float = 0.1,
    test: float = 0.1,
    seed: int | None = 42,
) -> DatasetSplit:
    """Shuffle and split rows into train/validation/test.

    Provide ``seed=None`` for a fresh shuffle every call, or an int for a
    reproducible split that does not depend on input ordering.
    """
    total = train + validation + test
    if abs(total - 1.0) > 1e-6:
        raise ValueError("train + validation + test must sum to 1.0")
    records = list(rows)
    if seed is None:
        random.Random().shuffle(records)
    else:
        records.sort(key=lambda record: _stable_key(record, seed))

    n = len(records)
    n_train = int(round(n * train))
    n_validation = int(round(n * validation))
    return DatasetSplit(
        train=records[:n_train],
        validation=records[n_train : n_train + n_validation],
        test=records[n_train + n_validation :],
    )


def split_by_label(
    rows: Iterable[dict[str, Any]],
    label: str,
    *,
    train: float = 0.8,
    validation: float = 0.1,
    test: float = 0.1,
    seed: int | None = 42,
) -> DatasetSplit:
    """Stratified split: every label gets the same train/val/test proportions."""
    buckets: dict[Any, list[dict[str, Any]]] = {}
    for record in rows:
        buckets.setdefault(record.get(label), []).append(record)

    result = DatasetSplit(train=[], validation=[], test=[])
    for index, (_, bucket) in enumerate(sorted(buckets.items(), key=lambda item: str(item[0]))):
        part = split_rows(bucket, train=train, validation=validation, test=test, seed=(seed or 0) + index)
        result.train.extend(part.train)
        result.validation.extend(part.validation)
        result.test.extend(part.test)
    return result
