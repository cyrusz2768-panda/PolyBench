import importlib.util
import json
import unittest
from contextlib import closing

from polybench import dashboard, report
from polybench.baseline import load_baseline


class DashboardTest(unittest.TestCase):
    def test_math_cell(self):
        with closing(dashboard.demo()) as db:
            run, actual, cases, metrics = report.evaluate(db, "demo")
            selected = [c for c in cases if c.row["mode"] == "base" and c.row["round_no"] == 1]
            cell = dashboard.cells(selected)["zh", "math"]
            data = json.loads(dashboard.export(run, actual, cell, metrics["comparisons"]))
            db.execute("CREATE TEMP TABLE answers(qid TEXT PRIMARY KEY, expected REAL)")
            db.executemany("INSERT INTO answers VALUES (?, ?)", [
                (s.question_id, float(s.reference["value"])) for s in load_baseline()
                if s.task == "math" and s.input_language == "zh"])
            correct, received = db.execute("""
                SELECT SUM(CAST(REPLACE(output_text, '%', '') AS REAL) = expected), COUNT(*)
                FROM final_results JOIN answers ON question_id=qid
                WHERE mode='base' AND round_no=1 AND input_language='zh' AND status='ok'
            """).fetchone()
            self.assertEqual(data["summary"]["accuracy"], data["cells"][0]["accuracy"])
            self.assertEqual(data["summary"]["accuracy"], {
                "numerator": correct, "denominator": received, "value": correct / received})
            self.assertEqual(len(data["cases"]), received)
            self.assertEqual(data["source"], "示例")

    def test_free_text_excluded(self):
        with closing(dashboard.demo()) as db:
            db.execute("UPDATE attempts SET output_text='private response', actual_model='Bearer sensitive'")
            run, actual, cases, metrics = report.evaluate(db, "demo")
            result = dashboard.export(run, actual, cases[:1], metrics["comparisons"])
            self.assertNotIn("private response", result)
            self.assertNotIn("sensitive", result)

    @unittest.skipUnless(importlib.util.find_spec("streamlit"), "optional dashboard dependencies")
    def test_entry(self):
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_file("dashboard.py", default_timeout=15).run()
        app.sidebar.selectbox[-1].select(1).run()
        self.assertIn("1 / 10", app.button(key="cell_zh_math").label)
        app.button(key="cell_zh_math").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.subheader[0].value, "中文 · 数学")
        self.assertEqual(app.metric[0].value, "10.0%")
        app.button[0].click().run()
        self.assertEqual(app.sidebar.selectbox[-1].value, 1)
        self.assertTrue(app.get("plotly_chart"))
        for mode in ("switch", "mixed"):
            app.sidebar.selectbox[2].select(mode).run()
            self.assertFalse(app.exception)
            self.assertEqual(app.metric[3].label, "配对相同比例")
