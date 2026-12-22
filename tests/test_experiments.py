import unittest
from collections import Counter
from decimal import Decimal

from polybench.baseline import load_baseline
from polybench.dataset import LANGUAGES
from polybench.experiments import arm, expand
from polybench.scoring import judge, score


class ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = load_baseline()
        cls.switch = expand(cls.base, "switch")
        cls.mixed = expand(cls.base, "mixed")

    def test_plan_and_accepted_answers(self):
        samples = expand(self.base, "all")
        self.assertEqual(samples, self.base + self.switch + self.mixed)
        counts = Counter((s.mode, arm(s.mode, s.input_language, s.target_language)) for s in samples)
        self.assertEqual(counts, {("base", "base"): 160, ("switch", "control"): 4,
                                  ("switch", "treatment"): 12, ("mixed", "control"): 4,
                                  ("mixed", "treatment"): 4})
        for s in self.switch + self.mixed:
            result = score(s, s.accepted_answer)
            self.assertTrue(result.correct and result.compliant)
            self.assertNotIn(s.rationale, s.request_text)
            self.assertNotIn(s.accepted_answer, s.prompt)

    def test_switch_fixed_source_and_four_targets(self):
        for source in LANGUAGES:
            base, = expand(self.base, "base", "math-001", source)
            samples = expand(self.base, "switch", language=source)
            self.assertEqual(tuple(s.target_language for s in samples), LANGUAGES)
            self.assertEqual({s.prompt for s in samples}, {base.prompt})
            self.assertEqual(len({s.instruction for s in samples}), 4)
            self.assertTrue(all(s.reference == base.reference for s in samples))
        self.assertEqual(expand(self.base, "switch", "logic-001"), [])

    def test_mixed_matching_and_filter(self):
        self.assertEqual({s.task for s in self.mixed}, {"math", "logic", "extract", "format"})
        for task, english, french in [
            ("math", "rises by 20%", "prix initial"),
            ("logic", "blue label", "est-il archivé"),
            ("extract", "pending confirmation", "dans le Nord"),
            ("format", "12 boxes", "cartons restants"),
        ]:
            control, test = expand(self.base, "mixed", task + "-001", "zh")
            self.assertEqual((control.input_language, test.input_language), ("zh", "mixed"))
            self.assertEqual(control.target_language, test.target_language)
            self.assertEqual(control.instruction, test.instruction)
            self.assertEqual(control.reference, test.reference)
            self.assertEqual(control.question_sha256, test.question_sha256)
            self.assertNotEqual(control.prompt, test.prompt)
            for pattern in ("[一-龥]", english, "[ぁ-ん]", french):
                self.assertRegex(test.prompt, pattern)
        self.assertEqual(expand(self.base, "mixed", language="en"), [])

    def test_direction_and_language_are_independent(self):
        sample = next(s for s in self.switch if s.input_language == "zh" and s.target_language == "ja")
        decision = judge(sample, "Le prix a baissé de 4,00 %.")
        self.assertTrue(decision.score.correct)
        self.assertTrue(decision.format_ok)
        self.assertEqual(decision.language, "fr")
        self.assertFalse(decision.score.compliant)
        for text, lang, value in [
            ("最終価格は元の価格より４％上がりました。", "ja", 4),
            ("The price rose by 4%.", "en", 4),
            ("Le prix a augmenté de 4,5 %.", "fr", Decimal("4.5")),
            ("价格上涨了4%。", "zh", 4),
        ]:
            result = judge(sample, text)
            self.assertEqual(result.language, lang)
            self.assertEqual(result.score.normalized, value)
            self.assertFalse(result.score.correct)
            self.assertEqual(result.score.compliant, lang == "ja")
        for text in ("-4%", "−４％"):
            result = judge(sample, text)
            self.assertTrue(result.score.correct)
            self.assertFalse(result.format_ok)
            self.assertEqual(result.language, "unknown")
        for text in ("4% or -4%", "It decreased by -4%.", "価格", ""):
            self.assertEqual(judge(sample, text).score.status, "unparseable")
        self.assertIsNone(judge(self.base[0], "-4%").language)
