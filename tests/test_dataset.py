import json
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from polybench.dataset import load_samples


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.line = Path("data/questions.jsonl").read_text(encoding="utf-8").splitlines()[0]
        self.row = json.loads(self.line)

    def load(self, text):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "questions.jsonl"
            path.write_text(text, encoding="utf-8")
            return load_samples(path)

    def test_base_matrix(self):
        samples = load_samples()
        expected = {(task, lang): 10 for task in ("math", "logic", "extract", "format")
                    for lang in ("zh", "en", "ja", "fr")}
        self.assertEqual(Counter((s.task, s.input_language) for s in samples), expected)
        self.assertEqual(len(samples), 160)
        self.assertEqual(len({s.question_id for s in samples}), 40)
        self.assertEqual(len({(s.question_id, s.input_language) for s in samples}), 160)
        groups = {}
        for s in samples:
            self.assertEqual(s.target_language, s.input_language)
            self.assertEqual(s.mode, "base")
            self.assertEqual(s.request_text, f"{s.prompt}\n{s.instruction}")
            first = groups.setdefault(s.question_id, s)
            self.assertEqual(s.reference, first.reference)
            self.assertEqual(s.scorer, first.scorer)
            self.assertEqual(s.question_sha256, first.question_sha256)

    def test_missing_or_empty_translation(self):
        for field in ("prompts", "instructions", "accepted_answers"):
            for value in (None, "", "  ", 42):
                row = json.loads(self.line)
                if value is None:
                    del row[field]["fr"]
                else:
                    row[field]["fr"] = value
                with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, field):
                    self.load(json.dumps(row))

    def test_duplicate_question(self):
        with self.assertRaisesRegex(ValueError, r":2 .*math-001.*zh"):
            self.load(self.line + "\n" + self.line)

    def test_repeated_language_key(self):
        duplicate = self.line.replace('"zh":', '"zh":"extra","zh":', 1)
        with self.assertRaisesRegex(ValueError, "重复 JSON 键.*zh"):
            self.load(duplicate)

    def test_invalid_metadata_or_reference(self):
        for field, value in [
            ("dataset_version", "future"), ("question_id", "logic-001"),
            ("scorer", "id_set"), ("rationale", ""),
            ("reference", {**self.row["reference"], "value": True}),
            ("reference", {**self.row["reference"], "unit": "ratio"}),
            ("reference", {**self.row["reference"], "tolerance": 1}),
            ("reference", {**self.row["reference"], "quantity": "unknown"}),
        ]:
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                self.load(json.dumps({**self.row, field: value}))

    def test_empty_or_malformed_file(self):
        for text in ("", "{", "null", self.line + "\n{}"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.load(text)

    def test_invalid_task_specific_reference(self):
        rows = {q["task"]: q for q in map(json.loads, Path("data/questions.jsonl")
                                          .read_text(encoding="utf-8").splitlines())}
        for task, ref in [
            ("logic", "maybe"), ("logic", True),
            ("extract", ["A1", "A1"]), ("extract", ["a1"]), ("extract", "NONE"),
            ("format", {"code": "X1", "count": -1}), ("format", {"code": "X1", "count": True}),
            ("format", {"code": " ", "count": 1}), ("format", {"code": "X1", "count": "1"}),
        ]:
            with self.subTest(ref=ref), self.assertRaisesRegex(ValueError, "标准答案"):
                self.load(json.dumps({**rows[task], "reference": ref}))
