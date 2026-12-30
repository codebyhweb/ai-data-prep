"""Minimal numeric preprocessing for tabular models."""

from __future__ import annotations

from typing import Any, Iterable

__all__ = ["min_max", "standardize", "one_hot", "fit_min_max", "fit_standardize"]


def fit_min_max(values: Iterable[float]) -> tuple[float, float]:
    numbers = [float(value) for value in values]
    if not numbers:
        return 0.0, 1.0
    low, high = min(numbers), max(numbers)
    return low, high


def min_max(values: Iterable[float]) -> list[float]:
    numbers = [float(value) for value in values]
    low, high = fit_min_max(numbers)
    if high == low:
        return [0.0 for _ in numbers]
    return [(value - low) / (high - low) for value in numbers]


def fit_standardize(values: Iterable[float]) -> tuple[float, float]:
    numbers = [float(value) for value in values]
    if not numbers:
        return 0.0, 1.0
    mean = sum(numbers) / len(numbers)
    variance = sum((value - mean) ** 2 for value in numbers) / len(numbers)
    return mean, (variance ** 0.5 or 1.0)


def standardize(values: Iterable[float]) -> list[float]:
    numbers = [float(value) for value in values]
    mean, stdev = fit_standardize(numbers)
    return [(value - mean) / stdev for value in numbers]


def one_hot(values: Iterable[Any]) -> tuple[list[str], list[list[int]]]:
    """Return ``(categories, vectors)`` for a categorical column."""
    items = list(values)
    categories = sorted({str(value) for value in items})
    index = {category: position for position, category in enumerate(categories)}
    rows = [[1 if category == str(value) else 0 for category in categories] for value in items]
    for row, value in zip(rows, items):
        row[index[str(value)]] = 1
    return categories, rows
