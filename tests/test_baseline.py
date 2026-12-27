import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from polybench.baseline import load_baseline
from polybench.dataset import QUESTIONS_PATH
from polybench.scoring import classify, score


class BaselineTests(unittest.TestCase):
    def setUp(self):
        lines = QUESTIONS_PATH.read_text(encoding="utf-8").splitlines()
        self.questions = {q["question_id"]: q for q in map(json.loads, lines)}
        self.manifest = json.loads(Path("data/reviews.json").read_text(encoding="utf-8"))
        self.reviews = self.manifest["questions"]

    def load(self):
        with TemporaryDirectory() as folder:
            questions = Path(folder) / "questions.jsonl"
            reviews = Path(folder) / "reviews.json"
            lines = [json.dumps(q, sort_keys=True) for q in self.questions.values()]
            questions.write_text("\n".join(lines), encoding="utf-8")
            reviews.write_text(json.dumps(self.manifest), encoding="utf-8")
            return load_baseline(questions, reviews)

    def test_reviewed_answers(self):
        groups = {}
        for s in load_baseline():
            result = score(s, s.accepted_answer)
            self.assertTrue(result.compliant)
            groups.setdefault(s.question_id, {})[s.input_language] = result
        self.assertEqual(len(groups), 40)
        for qid, scores in groups.items():
            with self.subTest(qid=qid):
                self.assertEqual(classify(scores), "all_correct")

    def test_reformatting_preserves_reviews(self):
        self.assertEqual(self.load(), load_baseline())

    def test_reject_mixed_snapshots(self):
        with self.assertRaisesRegex(ValueError, "题库版本"):
            load_baseline(path="data/m2.1/questions.jsonl")
        with self.assertRaisesRegex(ValueError, "复核记录与题库版本"):
            load_baseline(review_path="data/reviews.json", version="m2.1")
        with self.assertRaisesRegex(ValueError, "不支持的题库版本"):
            load_baseline(version="future")

    def test_unbalanced_matrix_with_40_questions(self):
        del self.questions["math-005"]
        self.questions["logic-011"] = {**self.questions["logic-001"], "question_id": "logic-011"}
        with self.assertRaisesRegex(ValueError, "math/zh.*10.*9"):
            self.load()

    def test_wrong_or_noncompliant_answer(self):
        for qid, lang, answer in [
            ("math-009", "fr", "15 %"),
            ("logic-010", "zh", "Unknown"),
            ("extract-003", "en", "P2"),
            ("extract-005", "ja", "B01、C3"),
            ("format-002", "fr", '{"code":"A04","count":"0"}'),
        ]:
            with self.subTest(qid=qid):
                answers = self.questions[qid]["accepted_answers"]
                original = answers[lang]
                answers[lang] = answer
                with self.assertRaisesRegex(ValueError, f"{qid}/{lang} 答案示例"):
                    self.load()
                answers[lang] = original

    def test_wrong_but_well_formed_reference(self):
        self.questions["logic-003"]["reference"] = "unknown"
        with self.assertRaisesRegex(ValueError, "logic-003/zh 答案示例"):
            self.load()

    def test_missing_or_extra_review(self):
        record = self.reviews.pop("math-003")
        with self.assertRaisesRegex(ValueError, "题号不匹配.*math-003"):
            self.load()
        self.reviews["math-003"] = record
        self.reviews["math-099"] = record
        with self.assertRaisesRegex(ValueError, "题号不匹配.*math-099"):
            self.load()

    def test_review_version(self):
        self.manifest["dataset_version"] = "m1.1"
        with self.assertRaisesRegex(ValueError, "复核记录与题库版本"):
            self.load()

    def test_unresolved_or_incomplete_review(self):
        original = self.reviews["format-005"]
        for field, value in [("status", "pending"), ("status", "disputed"),
                             ("notes", " "), ("revision", False), ("sha256", "")]:
            self.reviews["format-005"] = {**original, field: value}
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "format-005"):
                self.load()

    def test_translation_change_invalidates_review(self):
        row = self.questions["extract-002"]
        row["prompts"]["fr"] = row["prompts"]["fr"].replace("au moins", "plus de")
        with self.assertRaisesRegex(ValueError, "extract-002.*重新复核"):
            self.load()
