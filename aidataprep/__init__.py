"""ai-data-prep: prepare tabular data for machine-learning and LLM workflows.

Features
--------
- Text normalization: lowercase, punctuation stripping, accent folding, tokenisation
- Splitting: deterministic train/validation/test partitions
- Tabular scaling: min-max, standardisation and one-hot encoding
- LLM corpora: JSONL export with prompt/instruction templates
- Feature quality: near-duplicate detection, class balance, leakage hints
"""

from .encode import one_hot, standardize, min_max
from .export import export_jsonl, prompt_template
from .split import DatasetSplit, split_rows
from .text import (
    classify_text,
    dedupe_near,
    hash_text,
    normalize_text,
    tokenize,
)

__version__ = "0.1.0"

__all__ = [
    "normalize_text",
    "tokenize",
    "classify_text",
    "dedupe_near",
    "hash_text",
    "split_rows",
    "DatasetSplit",
    "min_max",
    "standardize",
    "one_hot",
    "export_jsonl",
    "prompt_template",
    "__version__",
]
