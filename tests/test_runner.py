import io
import json
import sqlite3
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from polybench import cli, runner, storage
from polybench.baseline import load_baseline
from polybench.providers import Reply
from polybench.runner import Config


class RunnerTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "test.sqlite3"
        sleep = patch("polybench.runner.time.sleep")
        self.sleep = sleep.start()
        self.addCleanup(sleep.stop)

    def command(self, *args):
        stream = io.StringIO()
        with redirect_stdout(stream):
            self.assertEqual(cli.main([*args, "--db", str(self.path)]), 0)
        return stream.getvalue()

    def test_full_plan_resume_and_export(self):
        self.assertIn("63/160", self.command("run", "full", "--stop-after", "63"))
        self.assertIn("63/160", self.command("status", "full"))
        self.assertEqual(len(self.command("export", "full").splitlines()), 63)
        with storage.database(self.path) as db:
            self.assertEqual(len(storage.pending(db, "full")), 97)
        self.assertIn("160/160", self.command("resume", "full"))
        with patch("polybench.providers.connect") as connect:
            self.command("resume", "full")
            connect.assert_not_called()
        final = self.command("export", "full")
        self.assertEqual(self.command("export", "full", "--attempts"), final)
        rows = [json.loads(line) for line in final.splitlines()]
        self.assertEqual(len(rows), 160)
        self.assertEqual(len({row["request_id"] for row in rows}), 160)
        for row, sample in zip(rows, load_baseline()):
            self.assertEqual(row["question_id"], sample.question_id)
            self.assertEqual(row["question_sha256"], sample.question_sha256)
            self.assertEqual(row["dataset_version"], sample.dataset_version)
            self.assertEqual(row["input_language"], sample.input_language)
            self.assertEqual(row["target_language"], sample.target_language)
            self.assertEqual(row["input_text"], sample.request_text)
            self.assertEqual(row["mode"], "base")
            self.assertEqual(row["attempt_no"], 1)
            self.assertEqual(row["is_final"], 1)
            self.assertGreaterEqual(row["elapsed_ms"], 0)
            self.assertIsNone(row["input_tokens"])

    def test_retry_history_resume_and_rounds(self):
        call = Mock(side_effect=[Reply("timeout"), Reply("rate_limit", http_status=429),
                                 Reply("ok", "−4%", "v1", 15, 7), Reply("ok", "0%", "v1")])
        with patch("polybench.providers.connect", return_value=(None, call)):
            self.command("run", "trial", "--question", "math-001", "--language", "ja",
                         "--rounds", "2", "--stop-after", "2", "--max-calls", "4")
            self.assertEqual(self.command("export", "trial"), "")
            self.command("resume", "trial")
        rows = list(map(json.loads, self.command("export", "trial", "--attempts").splitlines()))
        self.assertEqual([r["status"] for r in rows], ["timeout", "rate_limit", "ok", "ok"])
        self.assertEqual([r["attempt_no"] for r in rows], [1, 2, 3, 1])
        self.assertEqual([r["round_no"] for r in rows], [1, 1, 1, 2])
        self.assertEqual(rows[1]["http_status"], 429)
        self.assertEqual(rows[2]["input_tokens"], 15)
        self.assertEqual(rows[2]["output_tokens"], 7)
        self.assertEqual(list(map(json.loads, self.command("export", "trial").splitlines())),
                         rows[2:])
        self.assertEqual(call.call_count, 4)
        self.assertEqual(len({c.args for c in call.call_args_list}), 1)

    def test_kill_during_attempt_and_recovery(self):
        for limit in (1, 2):
            with self.subTest(limit=limit), storage.database(self.path, write=True) as db:
                name = f"kill-{limit}"
                with patch("polybench.providers.connect",
                           return_value=(None, Mock(side_effect=KeyboardInterrupt))):
                    with self.assertRaises(KeyboardInterrupt):
                        runner.start(db, name, Config(max_calls=limit),
                                     question="math-001", language="zh")
                self.assertEqual(list(storage.results(db, name)), [])
            with storage.database(self.path, write=True) as db:
                runner.resume(db, name)
                stats = runner.resume(db, name)
                self.assertEqual(stats["attempts"], limit)
                self.assertEqual(stats["finished"], 1)
                self.assertEqual(stats["failed"], int(limit == 1))
                rows = list(storage.results(db, name, attempts=True))
                self.assertEqual(rows[0]["status"], "interrupted")
                self.assertIsNone(rows[0]["elapsed_ms"])
                self.assertEqual(rows[-1]["is_final"], 1)

    def test_total_cap_reserves_first_attempts_and_limits_retries(self):
        with storage.database(self.path, write=True) as db:
            for cap, expected in [(5, [2, 1, 1, 1]), (20, [3] * 4)]:
                name = f"cap-{cap}"
                call = Mock(return_value=Reply("timeout"))
                with patch("polybench.providers.connect", return_value=(None, call)):
                    runner.start(db, name, Config(max_calls=cap), question="math-001",
                                 stop_after=1)
                    stats = runner.resume(db, name)
                    runner.resume(db, name)
                self.assertEqual(stats["failed"], 4)
                self.assertEqual(call.call_count, sum(expected))
                self.assertEqual([r["attempt_no"] for r in storage.results(db, name)], expected)

    def test_nonretryable_failure_and_unique_final(self):
        call = Mock(return_value=Reply("http_error", http_status=401))
        with storage.database(self.path, write=True) as db, patch(
                "polybench.providers.connect", return_value=(None, call)):
            runner.start(db, "auth", Config(), question="math-001", language="fr")
            self.assertEqual(call.call_count, 1)
            row, = storage.results(db, "auth")
            self.assertIsNone(row["output_text"])
            self.assertEqual(row["http_status"], 401)
            with self.assertRaises(sqlite3.IntegrityError), db:
                db.execute("""INSERT INTO attempts(request_id, attempt_no, started_at, is_final)
                              VALUES (?, 2, 0, 1)""", (row["request_id"],))

    def test_rate_limit_applies_across_resume(self):
        with storage.database(self.path, write=True) as db, patch(
                "polybench.runner.time.time", side_effect=[10, 10.25, 12]):
            runner.start(db, "rate", Config(rpm=30), question="logic-001", stop_after=1)
            runner.resume(db, "rate", stop_after=1)
            self.sleep.assert_called_once_with(1.75)

    def test_model_version_guard_and_immutable_run_id(self):
        with storage.database(self.path, write=True) as db:
            with patch("polybench.providers.connect", return_value=("a", lambda _: Reply("ok", "x"))):
                runner.start(db, "same", Config(), question="math-001", stop_after=1)
            with self.assertRaisesRegex(ValueError, "已存在"):
                runner.start(db, "same", Config())
            with patch("polybench.providers.connect", return_value=("b", None)):
                with self.assertRaisesRegex(ValueError, "摘要"):
                    runner.resume(db, "same")
            self.assertEqual(storage.progress(db, "same")["attempts"], 1)

    def test_reject_invalid_plan_before_connecting(self):
        with storage.database(self.path, write=True) as db, patch(
                "polybench.providers.connect") as connect:
            for values in (dict(max_input_chars=5), dict(max_calls=159), dict(max_retries=-1),
                           dict(timeout=float("nan")), dict(rpm=-1), dict(provider="openai"),
                           dict(max_tokens=0), dict(temperature=float("inf"))):
                with self.subTest(values=values), self.assertRaises(ValueError):
                    runner.start(db, "bad", replace(Config(), **values))
            for options in (dict(question="missing"), dict(rounds=0), dict(rounds=2)):
                with self.assertRaises(ValueError):
                    runner.start(db, "bad", Config(), **options)
            connect.assert_not_called()
            self.assertEqual(db.execute("SELECT COUNT(*) FROM runs").fetchone()[0], 0)

    def test_single_writer_with_readers(self):
        with storage.database(self.path, write=True) as db:
            runner.start(db, "lock", Config(), stop_after=1)
            with self.assertRaisesRegex(ValueError, "运行锁"), storage.database(self.path, write=True):
                self.fail("second runner acquired the lock")
            self.assertIn("1/160", self.command("status", "lock"))
