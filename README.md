# ai-data-prep

Small, **dependency-free** toolkit for getting raw data ready for machine-learning
and LLM workflows: text normalisation, near-duplicate removal, reproducible
train/validation/test splits (with stratification), feature scaling, one-hot
encoding, JSONL export and prompt-template mapping.

Zero dependencies — pure Python 3.10+ standard library.

## Quickstart

```bash
python -m aidataprep data/reviews.jsonl --dedupe --split
python -m aidataprep data/reviews.jsonl --output clean.jsonl
```

Python API:

```python
from aidataprep import (
    normalize_text, dedupe_near, split_rows,
    standardize, one_hot, prompt_template, export_jsonl,
)
from aidataprep.export import read_jsonl

rows = read_jsonl("data/reviews.jsonl")
for row in rows:
    row["text"] = normalize_text(row["text"])

unique, dropped = dedupe_near(rows, threshold=0.8)
mapper = prompt_template("Feedback: {{input}}", input_field="text", output_field="label")
split = split_rows([mapper(row) for row in unique], train=0.7, validation=0.15, test=0.15)
export_jsonl(split.train, "train.jsonl")
```

Run the example:

```bash
python examples/pipeline.py
```

## Feature map

| Area | Functions |
| --- | --- |
| Text | `normalize_text`, `tokenize`, `classify_text`, `hash_text`, `cosine_jaccard` |
| Dedup | `dedupe_near` (exact hash + token Jaccard threshold) |
| Split | `split_rows`, `split_by_label`, `DatasetSplit` |
| Numeric | `min_max`, `standardize` |
| Categorical | `one_hot` |
| Export | `export_jsonl`, `read_jsonl`, `prompt_template`, `dataset_digest` |

## Development

```bash
python -m unittest discover -s tests -v
```

## License

MIT. See [LICENSE](LICENSE).
