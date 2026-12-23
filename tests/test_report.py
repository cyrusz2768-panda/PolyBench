import io
import json
import os
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from polybench import cli, release, report, runner, storage
from polybench.baseline import load_baseline
from polybench.experiments import expand
from polybench.providers import Reply
from polybench.runner import Config
from polybench.scoring import SCORING_VERSION


def fraction(metric):
    return metric["numerator"], metric["denominator"]


class ReportTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "reports.sqlite3"
        connection = storage.database(self.path, write=True)
        self.db = connection.__enter__()
        self.addCleanup(connection.__exit__, None, None, None)

    def answered(self, answers, **options):
        replies = [a if isinstance(a, Reply) else Reply("ok", a, "model") for a in answers]
        call = Mock(side_effect=replies)
        with patch("polybench.providers.connect", return_value=(None, call)), \
                patch("polybench.runner.time.sleep"):
            runner.start(self.db, "trial", Config(max_calls=max(200, len(replies))), **options)
        self.assertEqual(call.call_count, len(replies))
        return report.build(self.db, "trial")

    def assert_replay(self):
        payload = json.loads(json.dumps(release.export(self.db, "trial")))
        self.assertEqual(release.replay(payload), report.evaluate(self.db, "trial")[3])

    def test_two_rounds_all_arms_and_missing_final(self):
        samples = expand(load_baseline(), "all")
        result = self.answered([s.accepted_answer for s in samples] * 2, rounds=2, mode="all")
        self.assert_replay()
        self.assertEqual(len(result["cases"]), 368)
        self.assertFalse(any(result["archive"].values()))
        self.assertEqual([len(c["pairs"]) for c in result["comparisons"]], [12, 4, 12, 4])
        for c in result["comparisons"]:
            self.assertEqual(c["agreement"]["value"], 1)
        for row in result["rounds"]:
            self.assertEqual(row["accuracy"]["value"], 1)
            self.assertEqual(row["compliance"]["value"], 1)
            if row["mode"] == "base":
                self.assertEqual(row["planned"], 160)
                self.assertEqual(fraction(row["consistency"]), (40, 40))
            else:
                self.assertNotIn("consistency", row)
        self.assertEqual([fraction(r["stability"]) for r in result["repeats"]],
                         [(160, 160), (4, 4), (12, 12), (4, 4), (4, 4)])
        with self.db:
            self.db.execute("DELETE FROM attempts WHERE request_id=4")
        changed = report.build(self.db, "trial")
        self.assert_replay()
        first = changed["rounds"][0]
        self.assertEqual(fraction(first["coverage"]), (159, 160))
        self.assertEqual(fraction(first["group_coverage"]), (39, 40))
        self.assertEqual(fraction(first["consistency"]), (39, 39))
        self.assertEqual((first["pending"], first["failed"]), (1, 0))
        self.assertEqual(fraction(changed["repeats"][0]["repeat_coverage"]), (159, 160))
        self.assertEqual(changed["rounds"][1:], result["rounds"][1:])
        self.assertEqual(changed["comparisons"], result["comparisons"])

    def test_retries_latency_and_incomplete_repeats(self):
        self.answered([Reply("timeout"), Reply("ok", "-4%", "model", 20, 0), "0%", "0%", "-4%",
                       "－４％", "0%", "-4.0%", Reply("http_error")], question="math-001", rounds=2)
        with self.db:
            self.db.execute("UPDATE attempts SET elapsed_ms=CASE WHEN status='ok' THEN request_id ELSE 999 END")
        runner.resume(self.db, "trial")
        self.assert_replay()
        result = report.build(self.db, "trial")
        first, second = result["rounds"]
        self.assertEqual((first["retries"], first["failed"]), (1, 0))
        self.assertEqual(fraction(first["latency_ms"]), (10, 4))
        self.assertEqual(first["input_tokens"], {"total": 20, "reported": 1})
        self.assertEqual(first["output_tokens"], {"total": 0, "reported": 1})
        self.assertEqual(fraction(first["accuracy"]), (2, 4))
        self.assertEqual(fraction(first["consistency"]), (0, 1))
        self.assertEqual(fraction(second["accuracy"]), (2, 3))
        self.assertEqual(fraction(second["failure_rate"]), (1, 4))
        self.assertEqual(fraction(second["latency_ms"]), (18, 3))
        self.assertIsNone(second["consistency"]["value"])
        self.assertEqual(fraction(result["repeats"][0]["stability"]), (2, 3))
        self.assertEqual(result["archive"]["divergent"], [1, 2, 3, 4])
        self.assertEqual(result["archive"]["wrong_answer"], [2, 3, 6])
        self.assertEqual(result["archive"]["request_failed"], [8])
        self.assertEqual(result["cases"][0]["attempt_no"], 2)
        self.assertEqual(result, report.build(self.db, "trial"))

    def test_consistent_wrong_and_unparseable(self):
        result = self.answered(["0%", "0%", "０％", "0,0 %", "-4%", "-4", "-4%", "-4%"],
                               question="math-001", rounds=2)
        first, second = result["rounds"]
        self.assertEqual(first["groups"], {"consistent_wrong": 1})
        self.assertEqual(fraction(first["accuracy"]), (0, 4))
        self.assertEqual(fraction(first["consistency"]), (1, 1))
        self.assertEqual(fraction(second["accuracy"]), (3, 4))
        self.assertEqual(fraction(second["group_coverage"]), (0, 1))
        self.assertEqual(result["archive"]["unparseable"], [6])
        self.assertEqual(fraction(result["repeats"][0]["stability"]), (0, 3))

    def test_no_success_and_pending_round(self):
        result = self.answered([Reply("http_error")] * 4, question="logic-001", rounds=2, stop_after=4)
        first, second = result["rounds"]
        self.assertEqual(first["failed"], 4)
        self.assertEqual(second["pending"], 4)
        self.assertIsNone(second["failure_rate"]["value"])
        for row in (first, second):
            for metric in ("accuracy", "compliance", "consistency", "latency_ms"):
                self.assertIsNone(row[metric]["value"])
        self.assertIn("无数据", "\n".join(report.render(result)))
        self.assertEqual(result["archive"]["request_failed"], [1, 2, 3, 4])

    def test_language_and_format_errors(self):
        result = self.answered(["无法确定", "No", "?", "Unknown"], question="logic-001")
        row, = result["rounds"]
        self.assertEqual(fraction(row["accuracy"]), (2, 4))
        self.assertEqual(fraction(row["compliance"]), (2, 4))
        self.assertEqual(result["archive"]["wrong_language"], [4])
        self.assertEqual(result["archive"]["wrong_answer"], [2])
        self.assertEqual(result["archive"]["format_violation"], [3])
        self.assertEqual(result["archive"]["unparseable"], [3])

    def test_control_pairing_and_append_only_reviews(self):
        result = self.answered(["下降了4%。", "-4%", "It decreased by 4%.", "Le tarif a chuté de 3 %."],
                               mode="switch", language="zh")
        self.assertEqual(result["archive"]["needs_review"], [2, 4])
        self.assertEqual(result["archive"]["wrong_language"], [3])
        self.assertEqual(fraction(result["comparisons"][0]["pair_coverage"]), (2, 3))
        report.review(self.db, "trial", 4, "fr", True, "-4", "初审记录")
        report.review(self.db, "trial", 4, "fr", True, "-3", "复查原文，chuté de 3 % 表示下降 3%")
        updated = report.build(self.db, "trial")
        case = updated["cases"][3]
        self.assertEqual(len(case["reviews"]), 2)
        self.assertEqual(case["automatic"]["status"], "unparseable")
        self.assertEqual(case["normalized"], "-3")
        self.assertTrue(case["compliant"])
        self.assertFalse(case["correct"])
        self.assertEqual(updated["archive"]["needs_review"], [2])
        self.assertEqual(updated["archive"]["divergent"], [1, 4])
        self.assertEqual(fraction(updated["comparisons"][0]["agreement"]), (2, 3))
        self.assertEqual(list(storage.results(self.db, "trial"))[3]["output_text"], "Le tarif a chuté de 3 %.")

    def test_mixed_uses_the_matching_control(self):
        result = self.answered(["-4%", "0%", "无法确定", "无法确定", "A7,D4", "D4,A7",
                                '{"code":"R8","count":7}', Reply("http_error")], mode="mixed")
        pairs, = result["comparisons"]
        self.assertEqual(fraction(pairs["agreement"]), (2, 3))
        self.assertEqual(fraction(pairs["pair_coverage"]), (3, 4))
        self.assertEqual(result["archive"]["divergent"], [1, 2])
        self.assertEqual(result["archive"]["request_failed"], [8])

    def test_reject_invalid_reviews_and_snapshot_drift(self):
        runner.start(self.db, "trial", Config(), question="math-001")
        for reason in ("  ", "sk-synthetic-credential", "非切换题"):
            with self.assertRaises(ValueError):
                report.review(self.db, "trial", 1, "zh", True, None, reason)
        self.assertEqual(storage.reviews(self.db, "trial", SCORING_VERSION), {})
        with self.db:
            self.db.execute("UPDATE attempts SET actual_model='other' WHERE request_id=2")
        with self.assertRaisesRegex(ValueError, "实际模型"):
            report.build(self.db, "trial")
        with self.db:
            self.db.execute("UPDATE requests SET input_text='changed' WHERE request_id=1")
        with self.assertRaisesRegex(ValueError, "输入不匹配"):
            report.build(self.db, "trial")

    def test_legacy_database_and_separate_models(self):
        self.answered(["-4%"] * 4, question="math-001")
        runner.start(self.db, "second", Config(), question="math-001")
        self.db.execute("DROP TABLE reviews")
        stream = io.StringIO()
        with redirect_stdout(stream), patch("polybench.providers.connect") as connect:
            code = cli.main(["report", "trial", "second", "--db", str(self.path), "--json"])
            self.assertEqual(code, 0)
            connect.assert_not_called()
        reports = json.loads(stream.getvalue())
        self.assertEqual([r["actual_model"] for r in reports], ["model", "mock-v1"])
        self.assertEqual([len(r["cases"]) for r in reports], [4, 4])

    def test_switch_cli_review_and_resume(self):
        args = ["demo", "--db", str(self.path.parent / "cli.sqlite3")]

        def command(*argv):
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(cli.main(list(argv)), 0)
            return out.getvalue()

        self.assertIn("1/4", command("run", *args, "--mode", "switch", "--language", "ja",
                                     "--stop-after", "1"))
        self.assertIn("4/4", command("resume", *args))
        command("review", "demo", "1", *args[1:], "--language", "unknown", "--format", "fail",
                "--reason", "只有百分数，无法判断语言")
        record, = json.loads(command("report", *args, "--json"))
        self.assertEqual(record["cases"][0]["reviews"][0]["reason"], "只有百分数，无法判断语言")
        self.assertEqual(record["archive"]["needs_review"], [1, 2, 3, 4])
        self.assertIn("配对答案相同 3/3", command("report", *args))

    def test_review_validates_reason_and_percent_before_writing(self):
        runner.start(self.db, "trial", Config(), mode="switch", language="ja")
        for percent, reason in [(None, " "), (None, "sk-synthetic-credential"),
                                ("NaN", "复核"), ("4%", "复核")]:
            with self.assertRaises(ValueError):
                report.review(self.db, "trial", 1, "ja", True, percent, reason)
        self.assertFalse(storage.reviews(self.db, "trial", SCORING_VERSION))

    def test_report_redacts_nested_data(self):
        self.answered(['{"code":"secret-test","count":7}'], question="format-001", language="en")
        stream = io.StringIO()
        with redirect_stdout(stream), patch.dict(os.environ, OPENAI_API_KEY="secret-test"):
            self.assertEqual(cli.main(["report", "trial", "--db", str(self.path), "--json"]), 0)
        self.assertNotIn("secret-test", stream.getvalue())
        self.assertIn("[REDACTED]", stream.getvalue())
