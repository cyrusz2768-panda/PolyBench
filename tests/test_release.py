import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from polybench import dashboard, release, report, runner, storage
from polybench.baseline import load_baseline
from polybench.dataset import DATASET_VERSION
from polybench.seed import seed


class ReleaseTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "demo.sqlite3"
        seed(self.path)

    def test_snapshot_replay(self):
        before = self.path.read_bytes()
        seed(self.path)
        self.assertEqual(before, self.path.read_bytes())
        with storage.database(self.path, write=True) as db:
            db.execute("UPDATE attempts SET output_text='private response', actual_model='private model' WHERE request_id=1")
            db.execute("UPDATE attempts SET actual_model='private model'")
            db.execute("UPDATE runs SET model='private model'")
            data = json.dumps(release.export(db, "demo"))
            self.assertNotIn("private", data)
            self.assertNotIn("normalized", data)
            self.assertEqual(release.replay(json.loads(data)), report.evaluate(db, "demo")[3])

    def test_historical_run_keeps_its_original_input_and_version(self):
        original = load_baseline(version="m2.1")
        with storage.database(self.path, write=True) as db:
            self.assertEqual(release.export(db, "demo")["dataset"], DATASET_VERSION)
            with patch("polybench.runner.load_baseline", return_value=original):
                runner.start(db, "old", runner.Config(), question="extract-004", language="ja")
            payload = release.export(db, "old")
            self.assertEqual(payload["dataset"], "m2.1")
            self.assertEqual(release.replay(payload), report.evaluate(db, "old")[3])
            with self.assertRaisesRegex(ValueError, "对应版本"):
                release.replay(dict(payload, dataset="future"))
            db.execute("UPDATE runs SET dataset_version=? WHERE run_id='old'", (DATASET_VERSION,))
            with self.assertRaisesRegex(ValueError, "输入不匹配"):
                report.evaluate(db, "old")

    def test_static_demo_displays_archived_japanese_prompt(self):
        run, _, cases, _ = dashboard.readonly_demo(None)
        self.assertEqual(run["dataset_version"], "m2.1")
        example = next(c.row for c in cases if c.row["question_id"] == "extract-004"
                       and c.row["input_language"] == "ja")
        self.assertIn("10:00を含む", example["input_text"])
        with storage.database(self.path) as db:
            current, _, cases, _ = dashboard.readonly_demo(db)
            self.assertEqual(current["dataset_version"], DATASET_VERSION)
            self.assertNotIn("10:00を含む", cases[example["request_id"] - 1].row["input_text"])

    @unittest.skipUnless(importlib.util.find_spec("streamlit"), "dashboard dependencies")
    def test_locked(self):
        from streamlit.testing.v1 import AppTest
        with patch.dict(os.environ, POLYBENCH_DEMO_ONLY="1", POLYBENCH_DEMO_PATH=str(self.path),
                        POLYBENCH_DB="/missing"), patch("polybench.providers.connect", side_effect=AssertionError):
            app = AppTest.from_file("dashboard.py", default_timeout=20).run()
            self.assertFalse(app.sidebar.radio)
            app.button(key="cell_zh_math").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.subheader[0].value, "中文 · 数学")

    def test_replay_rejects_duplicate_and_invalid_scores(self):
        with storage.database(self.path) as db:
            data = release.export(db, "demo")
        rows = data["rows"]
        for change in [rows[0], dict(rows[1], answer_class=None),
                       dict(rows[1], correct=False), dict(rows[1], arm="control"),
                       dict(rows[1], attempts=0), dict(rows[1], status="other"),
                       dict(rows[1], elapsed_ms=-1), dict(rows[1], round_no=0)]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                release.replay(dict(data, rows=[rows[0], change, *rows[2:]]))

    def test_p2_rejects_relabeled_or_retried_m6_rows(self):
        from results.p2 import analysis
        data = json.loads(Path("results/m6/qwen.json").read_text(encoding="utf-8"))
        plan = [(r["round_no"], r["mode"], r["question_id"], r["input_language"], r["target_language"])
                for r in data["rows"]]
        retried = [dict(data["rows"][0], attempts=2), *data["rows"][1:]]
        for change in (dict(dataset=DATASET_VERSION), dict(source="示例"), dict(rows=retried)):
            with patch.object(Path, "read_text", return_value=json.dumps(dict(data, **change))):
                with self.assertRaises(ValueError):
                    analysis.load("qwen", plan)

    def test_formal_report_rejects_wrong_version_or_plan_even_at_552_rows(self):
        from contextlib import redirect_stdout
        import io
        from results.m6.summary import render
        data = json.loads(Path("results/m6/qwen.json").read_text(encoding="utf-8"))
        path = self.path.with_suffix(".json")
        path.write_text(json.dumps(dict(data, dataset=DATASET_VERSION)), encoding="utf-8")
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "原始题库版本"):
            render(path)
        data["rows"][0]["round_no"] = 4
        path.write_text(json.dumps(data), encoding="utf-8")
        with redirect_stdout(io.StringIO()), self.assertRaises(ValueError):
            render(path)

    @unittest.skipUnless(importlib.util.find_spec("streamlit"), "dashboard dependencies")
    def test_modified_mock_snapshot_is_rejected_before_rendering(self):
        from streamlit.testing.v1 import AppTest
        for sql in [
            "UPDATE attempts SET output_text='fictional-private' WHERE request_id=1",
            "UPDATE attempts SET finish_reason='fictional-private' WHERE request_id=1",
            "UPDATE requests SET round_no=3 WHERE request_id=1",
            "DELETE FROM attempts WHERE request_id=1",
            "INSERT INTO reviews(request_id,attempt_no,scoring_version,language,format_ok,reason) "
            "VALUES(161,1,'m4.1','zh',1,'fictional-private')",
        ]:
            with self.subTest(sql=sql), storage.database(self.path, write=True) as db:
                db.execute(sql)
                db.commit()
                with patch.dict(os.environ, POLYBENCH_DEMO_ONLY="1", POLYBENCH_DEMO_PATH=str(self.path)):
                    app = AppTest.from_file("dashboard.py", default_timeout=15).run()
                    self.assertTrue(app.error)
                    self.assertFalse(app.exception or app.get("download_button") or app.sidebar.selectbox)
                    self.assertNotIn("fictional-private", str(app))
            self.path.unlink()
            seed(self.path)

    @unittest.skipUnless(importlib.util.find_spec("streamlit"), "dashboard dependencies")
    def test_locked_without_database_never_connects(self):
        from streamlit.testing.v1 import AppTest
        with patch.dict(os.environ, POLYBENCH_DEMO_ONLY="1", POLYBENCH_DEMO_PATH=""), \
                patch("polybench.providers.connect") as connect, patch("sqlite3.connect") as database:
            app = AppTest.from_file("dashboard.py", default_timeout=15).run()
            connect.assert_not_called()
            database.assert_not_called()
            self.assertFalse(app.exception or app.sidebar.radio)
            self.assertEqual(app.metric[0].value, "2.5%")
            app.button(key="cell_zh_math").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.metric[0].value, "10.0%")
