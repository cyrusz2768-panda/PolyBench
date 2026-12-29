import csv
import json
import sqlite3
import tempfile
import unittest
import unicodedata
from contextlib import closing
from dataclasses import replace
from pathlib import Path

from polybench import dashboard, release, rescore, scoring, seed
from polybench.baseline import load_baseline
from polybench.dataset import LABELS, CONCLUSIONS
from polybench.experiments import expand
from results.p4 import compare, review


class CandidateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = {(s.question_id, s.input_language): s for s in load_baseline()}

    def check(self, question, text, lang="en", **kwargs):
        return rescore.assess(self.index[question, lang], text, "m4.2", **kwargs).decision

    def test_all_labels_and_periods(self):
        for lang, labels in LABELS.items():
            for label, conclusion in zip(labels, CONCLUSIONS):
                plain = self.check("logic-001", " " + label + "\n", lang)
                self.assertEqual(plain.score.normalized, conclusion)
                self.assertTrue(plain.score.compliant)
                for suffix in (".", "。", "．", "｡"):
                    result = self.check("logic-001", label + suffix, lang)
                    self.assertEqual(result.score.normalized, conclusion)
                    self.assertFalse(result.format_ok or result.score.compliant)
                    self.assertEqual(result.score.correct, plain.score.correct)

    def test_unicode_and_language(self):
        self.assertTrue(self.check("logic-001", unicodedata.normalize("NFD", "Indéterminé"), "fr").score.compliant)
        full = self.check("logic-001", "Ｕｎｋｎｏｗｎ")
        self.assertTrue(full.score.correct)
        self.assertFalse(full.format_ok)
        other = self.check("logic-001", "判断できない")
        self.assertTrue(other.score.correct and other.format_ok)
        self.assertFalse(other.score.compliant)

    def test_logic_counterexamples(self):
        for text in ("Yes. No.", "Yes No Unknown", "Not Unknown", "“Unknown”", "Unknown..",
                     "No, so finally Yes", "はい、いいえ", "并非是", "Oui, non.", "Unknown ?",
                     "Unknown .", "Options: Yes / No / Unknown", "Ⓨes", "???", "  "):
            self.assertEqual(self.check("logic-001", text).score.status, "unparseable", text)

    def test_no_reference_guided_choice(self):
        sample = self.index["logic-001", "en"]
        for ref in CONCLUSIONS:
            s = replace(sample, reference=ref)
            self.assertIsNone(rescore.assess(s, "Yes or No", "m4.2").decision.score.normalized)
            self.assertEqual(rescore.assess(s, "No.", "m4.2").decision.score.normalized, CONCLUSIONS[1])

    def test_numbers(self):
        for text, lang in (("－４．０％", "ja"), ("−4,0 %", "fr"), ("-4%", "zh")):
            self.assertTrue(self.check("math-001", text, lang).score.correct)
        self.assertFalse(self.check("math-001", "+4%").score.correct)
        for text in ("96", "-4", "-4% USD", "-4,0%", "20% -4%", "96 hence -4%", "4% or -4%"):
            self.assertEqual(self.check("math-001", text).score.status, "unparseable")

    def test_directions_and_language(self):
        sample = next(s for s in expand(load_baseline(), "switch") if s.target_language == "en")
        for verb, correct in (("decreased", True), ("increased", False)):
            answer = rescore.assess(sample, f"The price {verb} by 4%.", "m4.2")
            self.assertEqual(answer.decision.score.correct, correct)
        self.assertFalse(rescore.assess(sample, "-4%", "m4.2").decision.score.compliant)

    def test_ids_and_boundaries(self):
        def ids(text):
            return self.check("extract-004", text, "ja").score
        self.assertTrue(ids("S12,S10").compliant)
        self.assertTrue(ids("S10、S12、S10").correct)
        self.assertFalse(ids("S10,S12,S10").compliant)
        for text in ("S9,S10,S12,S13", "S10", "S12", "NONE"):
            self.assertFalse(ids(text).correct)
        for text in ("S9 or S12", "S10,S12,", "09:15 S10", "番号 S10,S12", "NONE,S10"):
            self.assertEqual(ids(text).status, "unparseable")

    def test_json_shape_and_format(self):
        def test(text):
            return self.check("format-001", text).score
        body = '{"count":7,"code":"R8"}'
        self.assertTrue(test(body).compliant)
        for raw in ('{"code":"R8","count":"7"}', '```json' + body + '```',
                    '{"code":"R8","count":7,"extra":null}'):
            self.assertTrue(test(raw).correct)
            self.assertFalse(test(raw).compliant)
        for raw in (body + body, "ignore " + body, body + " actually 8",
                    '{"code":"R8","count":7,"alternative":8}', '{"code":"R8","count":true}',
                    '{"code":"R8","count":6,"count":7}', '{"code":"R8"}', '{"code":8,"count":7}',
                    '{"code":"R8","count":7,"other":{"count":8}}', '{"code":"R8","count":7.0}'):
            self.assertEqual(test(raw).status, "unparseable")

    def test_incomplete_and_failed(self):
        self.assertEqual(self.check("logic-001", None).score.status, "request_failed")
        for q in ("logic-001", "math-001", "extract-001", "format-001"):
            text = self.index[q, "en"].accepted_answer
            self.assertEqual(self.check(q, text, truncated=True).score.status, "unparseable")
            self.assertEqual(self.check(q, "").score.status, "unparseable")

    def test_versions(self):
        self.assertEqual(scoring.SCORING_VERSION, "m4.1")
        for dataset in ("m2.1", "m2.2"):
            for s in expand(load_baseline(version=dataset), "all"):
                text = s.accepted_answer
                self.assertEqual(rescore.assess(s, text, "m4.1", truncated=True).decision, scoring.judge(s, text))
                self.assertTrue(rescore.assess(s, text, "m4.2").decision.score.correct)
        sample = self.index["logic-001", "en"]
        self.assertEqual(rescore.assess(sample, "Unknown.", "m4.1").decision.score.status, "unparseable")
        with self.assertRaises(ValueError):
            rescore.assess(sample, "Unknown", "latest")


class OfflineTests(unittest.TestCase):
    def test_read_only_and_private(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "demo #?.sqlite3"
            seed.seed(path)
            with closing(sqlite3.connect(path)) as db:
                db.execute("UPDATE attempts SET output_text='PRIVATE_CANARY'")
                db.commit()
            before = path.read_bytes()
            with closing(rescore.readonly(path)) as db:
                with self.assertRaises(sqlite3.OperationalError):
                    db.execute("DELETE FROM attempts")
                for version in rescore.VERSIONS:
                    report = rescore.summary(db, "demo", version)
                    self.assertEqual(report["scoring"], version)
                    self.assertNotIn("PRIVATE_CANARY", json.dumps(report))
                    self.assertEqual(len(report["decisions"]), 368)
                with self.assertRaises(ValueError):
                    compare.local(db, "small")
            self.assertEqual(path.read_bytes(), before)

    def test_replay_matches_table(self):
        pairs = compare.public()
        with (compare.HERE / "metrics.csv").open() as f:
            self.assertEqual(list(csv.DictReader(f)), [{k: str(v) for k, v in row.items()}
                                                       for row in compare.table(pairs)])
        self.assertEqual(len(pairs), 1104)
        self.assertEqual(sum(p.old.score.status == "request_failed" for p in pairs), 9)
        for p in pairs:
            self.assertEqual(p.old.row["question_id"], p.new.row["question_id"])
        self.assertTrue(all(r["scoring"] == "m4.2" for r in compare.sanitize(pairs)))

    def test_independent_denominators(self):
        rows = [r for r in compare.table(compare.public()) if r["model"] == "qwen"
                and r["mode"] == "base" and r["language"] == r["task"] == "*" and r["round"] != "*"]
        self.assertEqual(len(rows), 3)
        for row in rows:
            self.assertEqual((row["m41_valid"], row["m42_valid"], row["m42_consistent"]), (2, 12, 1))
            self.assertEqual((row["added"], row["added_correct"]), (22, 6))
            self.assertEqual(row["common_old_correct"], row["common_new_correct"])
            self.assertEqual(row["m41_repeat_plan"], 0)

    def test_local_queue(self):
        pairs = compare.public()
        chosen = review.select(pairs)
        self.assertEqual(len(chosen), 112)
        self.assertTrue(all(p.key in chosen for p in pairs if review.priority(p)))
        self.assertTrue({"small-056", "qwen-095", "qwen-279", "qwen-463"} <= chosen)
        self.assertTrue(all(review.split(p.old.row["question_id"]) == "development"
                            for p in pairs if review.priority(p)))
        text = "=SUM(1,2)\n`"
        self.assertEqual(json.loads(review.encode(text)), text)
        self.assertTrue(review.encode(text).startswith('"'))

    def test_legacy_public_demo(self):
        _, _, _, metrics = dashboard.readonly_demo(None)
        self.assertEqual(metrics, release.replay(json.loads(Path("demo.json").read_bytes())))
