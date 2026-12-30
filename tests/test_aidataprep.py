import json
import tempfile
import unittest
from pathlib import Path

from aidataprep import (
    DatasetSplit,
    classify_text,
    dedupe_near,
    export_jsonl,
    hash_text,
    min_max,
    normalize_text,
    one_hot,
    prompt_template,
    split_rows,
    standardize,
    tokenize,
)
from aidataprep.export import dataset_digest, read_jsonl
from aidataprep.split import split_by_label
from aidataprep.text import cosine_jaccard

ROOT = Path(__file__).resolve().parent.parent


class TextTests(unittest.TestCase):
    def test_normalize_text_defaults(self):
        self.assertEqual(normalize_text("  Hello,   WORLD!  "), "hello, world!")

    def test_normalize_text_options(self):
        result = normalize_text(
            "José @someone visited https://example.com/path!!!",
            strip_punctuation=True,
            redact_mentions=True,
            strip_urls=True,
        )
        self.assertEqual(result, "jose visited")

    def test_tokenize(self):
        self.assertEqual(tokenize("Hello, World! 42"), ["hello", "world", "42"])

    def test_classify_text(self):
        self.assertEqual(classify_text("https://example.com"), "url")
        self.assertEqual(classify_text("a@b.co"), "email")
        self.assertEqual(classify_text(""), "empty")
        self.assertEqual(classify_text("hello"), "prose")

    def test_hash_is_stable_and_short(self):
        self.assertEqual(hash_text("abc"), hash_text("abc"))
        self.assertEqual(len(hash_text("abc")), 12)

    def test_jaccard(self):
        self.assertEqual(cosine_jaccard("one two three", "one two three"), 1.0)
        self.assertEqual(cosine_jaccard("one two", "three four"), 0.0)

    def test_dedupe_near(self):
        rows = [
            {"text": "great product fast delivery"},
            {"text": "great product, fast delivery!"},
            {"text": "item broke after one day"},
        ]
        unique, duplicates = dedupe_near(rows, threshold=0.6)
        self.assertEqual(len(unique), 2)
        self.assertEqual(len(duplicates), 1)


class SplitTests(unittest.TestCase):
    def test_split_sizes_and_determinism(self):
        rows = [{"id": i, "text": f"item {i}"} for i in range(100)]
        first = split_rows(rows, seed=7)
        second = split_rows(rows, seed=7)
        self.assertEqual(first.sizes, (80, 10, 10))
        self.assertEqual(first.train, second.train)
        self.assertEqual(first.validation, second.validation)

    def test_split_bad_fractions(self):
        with self.assertRaises(ValueError):
            split_rows([], train=0.5, validation=0.5, test=0.5)

    def test_split_stratified(self):
        rows = [{"id": i, "label": "pos" if i % 2 else "neg"} for i in range(20)]
        split = split_by_label(rows, "label", train=0.6, validation=0.2, test=0.2)
        self.assertEqual(split.sizes, (12, 4, 4))
        # each class gets the same proportion in every split
        self.assertEqual(sum(1 for r in split.train if r["label"] == "pos"), 6)
        self.assertEqual(sum(1 for r in split.test if r["label"] == "pos"), 2)


class EncodeTests(unittest.TestCase):
    def test_min_max(self):
        self.assertEqual(min_max([1, 2, 3]), [0.0, 0.5, 1.0])

    def test_min_max_constant(self):
        self.assertEqual(min_max([5, 5]), [0.0, 0.0])

    def test_standardize(self):
        result = standardize([1, 2, 3])
        self.assertAlmostEqual(result[0], -1.224744871391589)
        self.assertAlmostEqual(sum(result), 0.0, places=6)

    def test_one_hot(self):
        categories, vectors = one_hot(["b", "a", "b"])
        self.assertEqual(categories, ["a", "b"])
        self.assertEqual(vectors, [[0, 1], [1, 0], [0, 1]])


class ExportTests(unittest.TestCase):
    def test_prompt_template(self):
        mapper = prompt_template("Review: {{input}}", input_field="text", output_field="label", system="be helpful")
        result = mapper({"text": "great", "label": "positive"})
        self.assertEqual(result["messages"][0]["role"], "system")
        self.assertEqual(result["messages"][1]["content"], "Review: great")
        self.assertEqual(result["messages"][2]["content"], "positive")

    def test_export_and_read_roundtrip(self):
        rows = [{"a": 1}, {"a": 2}]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "out.jsonl"
            count = export_jsonl(rows, path)
            loaded = read_jsonl(path)
        self.assertEqual(count, 2)
        self.assertEqual(loaded, rows)

    def test_digest(self):
        digest = dataset_digest([{"a": 1}, {"a": 2, "b": 3}, {}])
        self.assertEqual(digest["records"], 3)
        self.assertEqual(digest["fields"], {"a": 2, "b": 1})
        self.assertEqual(digest["empty"], 1)


if __name__ == "__main__":
    unittest.main()
