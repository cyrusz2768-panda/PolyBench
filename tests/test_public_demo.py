"""The Community Cloud entrypoint must work without secrets, SQLite or inference."""

import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from polybench import dashboard, release
from polybench.baseline import load_baseline
from polybench.experiments import expand


class PublicDataTest(unittest.TestCase):
    def test_public_results_match_published_replay(self):
        published = json.loads(Path("demo.json").read_bytes())
        run, actual, cases, stats = dashboard.readonly_demo(None)
        self.assertEqual((run["provider"], actual, len(cases)), ("mock", "mock-v1", 368))
        self.assertEqual(stats, release.replay(published))
        self.assertEqual((published["dataset"], run["dataset_version"]), ("m2.1", "m2.1"))
        plan = expand(load_baseline(version="m2.1"), "all")
        for index, case in enumerate(cases):
            sample = plan[index % len(plan)]
            self.assertEqual(case.row["round_no"], index // len(plan) + 1)
            self.assertEqual(case.row["input_text"], sample.request_text)
            self.assertEqual(case.row["question_sha256"], sample.question_sha256)
            self.assertEqual(case.row["output_text"], "-4%")
            self.assertNotIn("answer_class", case.row)
            self.assertFalse(case.reviews)

    def test_rejects_unreviewed_package_even_with_same_plan(self):
        data = json.loads(Path("demo.json").read_bytes())
        data["rows"][0]["elapsed_ms"] += 1
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "replacement.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            with patch.object(dashboard, "DEMO_PATH", path), self.assertRaises(ValueError):
                dashboard.readonly_demo(None)


@unittest.skipUnless(importlib.util.find_spec("streamlit"), "dashboard dependencies")
class PublicAppTest(unittest.TestCase):
    def start_app(self):
        from streamlit.testing.v1 import AppTest
        return AppTest.from_file("streamlit_app.py", default_timeout=20).run()

    def test_archived_japanese_input_and_four_language_panel(self):
        app = self.start_app()
        app.sidebar.selectbox[-1].select(2).run()
        app.button(key="cell_ja_extract").click().run()
        requests = app.selectbox[1]
        self.assertIn("#279 · extract-004 · 第 2 轮 · ja → ja", requests.options)
        requests.select(279).run()
        self.assertFalse(app.error or app.exception)
        self.assertIn("extract-004 · 第 2 轮", app.expander[0].label)
        displayed = [item.value for item in app.text]
        archive = [s for s in load_baseline(version="m2.1") if s.question_id == "extract-004"]
        old = next(s for s in archive if s.input_language == "ja")
        current = next(s for s in load_baseline() if s.question_id == "extract-004" and s.input_language == "ja")
        self.assertIn(old.request_text, displayed)
        self.assertNotIn(current.request_text, displayed)
        panel = [item.value for item in app.expander[0].text]
        for s in archive:
            self.assertTrue(any(text.endswith(s.prompt) for text in panel))
        self.assertFalse(any(text.endswith(current.prompt) for text in panel))
        self.assertEqual(panel.count("-4%"), 4)

    def test_no_fallback_for_missing_or_real_data(self):
        for path in (Path("missing/private.sqlite3"), Path("results/m6/qwen.json")):
            with self.subTest(path=path), patch.object(dashboard, "DEMO_PATH", path):
                app = self.start_app()
                self.assertTrue(app.error)
                self.assertNotIn(str(path), str(app.error[0].value))
                self.assertFalse(app.exception or app.metric or app.get("download_button"))
                self.assertFalse(app.sidebar.radio or app.sidebar.selectbox)

    def test_public_visit_ignores_local_settings_and_limits_download(self):
        from streamlit.delta_generator import DeltaGenerator
        downloads = []
        original = DeltaGenerator.download_button

        def capture(widget, label, data, *args, **kwargs):
            downloads.append(json.loads(data))
            return original(widget, label, data, *args, **kwargs)

        with patch.dict(os.environ, POLYBENCH_DEMO_ONLY="0", POLYBENCH_DB="private.sqlite3",
                        POLYBENCH_DEMO_PATH="private.sqlite3"), \
                patch("polybench.storage.database") as storage, patch("sqlite3.connect") as sqlite, \
                patch("polybench.runner.start") as runner, patch("polybench.providers.connect") as model, \
                patch.object(DeltaGenerator, "download_button", capture):
            app = self.start_app()
            self.assertFalse(app.exception or app.error or app.sidebar.radio)
            self.assertEqual([s.label for s in app.sidebar.selectbox],
                             ["模型", "模式", "任务", "输入语言", "目标语言", "轮次"])
            self.assertEqual(app.sidebar.selectbox[0].options, ["mock-v1"])
            self.assertIn("固定回答", app.text[0].value)
            self.assertIn("m2.1", app.text[0].value)
            self.assertIn("m4.1", app.text[0].value)
            self.assertEqual(app.metric[0].value, "2.5%")
            app.sidebar.selectbox[-1].select(1).run()
            app.button(key="cell_zh_math").click().run()
            self.assertEqual(app.metric[0].value, "10.0%")
            self.assertIn("math-002", app.expander[0].label)
            data = downloads[-1]
            self.assertEqual(data["source"], "示例")
            self.assertEqual(data["run"]["dataset_version"], "m2.1")
            self.assertEqual(data["scoring_version"], "m4.1")
            self.assertEqual(data["summary"]["accuracy"], {"numerator": 1, "denominator": 10, "value": 0.1})
            self.assertEqual([c["request_id"] for c in data["cases"]], list(range(1, 41, 4)))
            for row in data["cases"]:
                self.assertEqual(set(row), {"request_id", "question_id", "round_no", "mode", "arm",
                                            "input_language", "target_language", "task", "status",
                                            "correct", "compliant", "errors"})
            app.button[0].click().run()
            self.assertEqual(app.sidebar.selectbox[-1].value, 1)
            self.assertEqual(downloads[-1]["summary"]["planned"], 160)
            for mode in ("switch", "mixed"):
                app.sidebar.selectbox[1].select(mode).run()
                self.assertFalse(app.error or app.exception)
                self.assertEqual(app.metric[3].label, "配对相同比例")
            for operation in (storage, sqlite, runner, model):
                operation.assert_not_called()
