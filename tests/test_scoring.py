import unittest
from decimal import Decimal

from polybench.__main__ import report, verify
from polybench.dataset import load_samples
from polybench.metrics import Case, aggregate
from polybench.scoring import Judgment, Score, classify, score


class ScoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        samples = load_samples()
        cls.index = {(s.question_id, s.input_language): s for s in samples}
        cls.cases = verify(samples)

    def test_manual_table(self):
        self.assertEqual(len(self.cases), 10)
        self.assertEqual(classify(self.cases["localized-percent"]), "all_correct")
        self.assertEqual(classify(self.cases["json-format"]), "all_correct")
        self.assertEqual(classify(self.cases["unchanged"]), "consistent_wrong")
        self.assertIn("准确率 0/4 (0%)，四语一致率 1/1 (100%)", report([self.cases["unchanged"]]))

    def test_readme(self):
        groups = [self.cases["readme-rise"], self.cases["readme-discount"]]
        for lang in ("zh", "en", "ja", "fr"):
            self.assertEqual(sum(group[lang].correct for group in groups), 1)
        self.assertEqual(report(groups), "准确率 4/8 (50%)，四语一致率 0/2 (0%)，题组覆盖率 2/2 (100%)")

    def test_manual_groups_through_run_metrics(self):
        # Each manual scenario is an independent group even when it reuses a question.
        cases = []
        for name, scores in self.cases.items():
            for lang, result in scores.items():
                row = dict(mode="base", round_no=1, question_id=name, input_language=lang,
                           target_language=lang, attempts=1, elapsed_ms=10,
                           input_tokens=None, output_tokens=None)
                cases.append(Case(row, Judgment(result, result.compliant)))
        summary, = aggregate(cases)["rounds"]
        self.assertEqual(summary["groups"], {"all_correct": 4, "consistent_wrong": 1,
                                             "divergent": 3, "undetermined": 2})
        for key, n, d in [("accuracy", 28, 39), ("compliance", 21, 39), ("consistency", 5, 8),
                          ("group_coverage", 8, 10), ("coverage", 39, 40)]:
            self.assertEqual(summary[key], {"numerator": n, "denominator": d, "value": n/d})

    def test_missing_and_failed_answers(self):
        self.assertIn("准确率 3/4 (75%)", report([self.cases["unparseable"]]))
        self.assertIn("准确率 2/3 (67%)", report([self.cases["timeout"]]))
        self.assertIn("四语一致率 0/0 (无数据)，题组覆盖率 0/2",
                      report([self.cases["timeout"], self.cases["unparseable"]]))
        group = self.cases["localized-percent"].copy()
        del group["ja"]
        self.assertEqual(classify(group), "undetermined")
        self.assertIn("题组覆盖率 1/2", report([self.cases["localized-percent"], group]))
        self.assertIn("准确率 0/0 (无数据)", report([{}]))

    def test_numeric_boundaries(self):
        s = self.index["math-001", "en"]
        for raw in ("-4", "96", "-4,0%", "4% or -4%", "", "NaN%", "0.04", "－４％!"):
            self.assertEqual(score(s, raw), Score("unparseable", None, False, False))
        self.assertEqual(score(s, "+4%"), Score("parsed", 4, False, True))
        self.assertFalse(score(s, "-4.0000000000000001%").correct)
        self.assertEqual(score(self.index["math-001", "fr"], "−4,25 %").normalized, Decimal("-4.25"))
        self.assertTrue(score(self.index["math-001", "ja"], "－４．０％").correct)

    def test_three_valued_logic(self):
        s = self.index["logic-001", "en"]
        self.assertEqual(score(s, "NO"), Score("parsed", "no", False, True))
        self.assertEqual(score(s, "无法确定"), Score("parsed", "unknown", True, False))
        self.assertEqual(score(s, "Yes"), Score("parsed", "yes", False, True))

    def test_price_examples_do_not_answer_time_questions(self):
        duration = self.index["math-005", "fr"]
        self.assertEqual(score(duration, "Le prix a baissé de 20 %."),
                         Score("unparseable", None, False, False))
        self.assertEqual(score(duration, "−20,0 %"), Score("parsed", -20, True, True))
        self.assertEqual(score(self.index["math-007", "fr"], "Le prix a baissé de 25 %."),
                         Score("parsed", -25, True, False))

    def test_new_boundary_cases(self):
        self.assertTrue(score(self.index["extract-003", "en"], "NONE").correct)
        self.assertFalse(score(self.index["extract-005", "ja"], "B1,C3").correct)
        self.assertTrue(score(self.index["logic-004", "fr"], "Non").correct)
        self.assertTrue(score(self.index["logic-009", "ja"], "はい").correct)
        self.assertTrue(score(self.index["format-002", "zh"], '{"code":"A04","count":0}').correct)

    def test_extraction(self):
        s = self.index["extract-001", "zh"]
        for raw in ("NONE", "A7", "A7,B2,D4"):
            self.assertFalse(score(s, raw).correct)
            self.assertTrue(score(s, raw).compliant)
        for raw in ("A7,,D4", "a7,D4", "D4,", "A7,NONE"):
            self.assertEqual(score(s, raw).status, "unparseable")

    def test_json_fields(self):
        s = self.index["format-001", "ja"]
        self.assertTrue(score(s, '{"count": 7, "code":"R8"}').compliant)
        fenced = score(s, '```json\n{"count":7,"code":"R8"}\n```')
        self.assertTrue(fenced.correct)
        self.assertFalse(fenced.compliant)
        wrong = score(s, '{"count":5,"code":"R8"}')
        self.assertFalse(wrong.correct)
        self.assertTrue(wrong.compliant)
        for raw in ('{"code":"R8"}', '{"count":true,"code":"R8"}',
                    '{"count":7.0,"code":"R8"}', '{"count":7,"count":7,"code":"R8"}',
                    '{"count":7,"code":"R8","n":NaN}', '{"count":7,"code":"R8"}{}',
                    '[{"count":7,"code":"R8"}]', '{"count":7,"code":null}'):
            with self.subTest(raw=raw):
                self.assertEqual(score(s, raw).status, "unparseable")

    def test_invalid_nested_json_cannot_break_reporting(self):
        s = self.index["format-001", "en"]
        for raw in ('[' * 2000 + ']' * 2000, r'{"code":"\ud800","count":7}'):
            self.assertEqual(score(s, raw).status, "unparseable")
