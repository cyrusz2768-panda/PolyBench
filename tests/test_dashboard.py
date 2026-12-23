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


@unittest.skipUnless(importlib.util.find_spec("streamlit"), "dashboard dependencies")
class CaseBrowserTest(unittest.TestCase):
    def setUp(self):
        import os
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from polybench.seed import seed
        from polybench import storage
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "trial.sqlite3"
        seed(path)
        env = patch.dict(os.environ, POLYBENCH_DEMO_ONLY="0", POLYBENCH_DB=str(path))
        env.start()
        self.addCleanup(env.stop)
        connection = storage.database(path, write=True)
        self.db = connection.__enter__()
        self.addCleanup(connection.__exit__, None, None, None)

    def local(self):
        from streamlit.testing.v1 import AppTest
        self.db.commit()
        app = AppTest.from_file("dashboard.py", default_timeout=15).run()
        app.sidebar.radio[0].set_value("本地 SQLite").run()
        self.assertFalse(app.exception)
        return app

    def test_nested_redaction_and_long_text(self):
        marker = "sk-fictional-marker"
        self.db.execute("UPDATE attempts SET output_text=? WHERE request_id=121",
                        (json.dumps({"code": marker, "count": 7}),))
        self.db.execute("UPDATE attempts SET output_text=? WHERE request_id=122",
                        ("中文 日語 français English " * 500 + marker,))
        app = self.local()
        app.button(key="cell_zh_format").click().run()
        self.assertFalse(app.exception)
        self.assertNotIn(marker, " ".join(x.value for x in [*app.text, *app.json]))
        self.assertIn("[REDACTED]", app.json[0].value)
        self.assertIn("français English", " ".join(x.value for x in app.text))

    def test_same_question_same_round_and_batch_reset(self):
        from polybench import runner
        runner.start(self.db, "other", runner.Config(), question="math-001")
        self.db.execute("UPDATE runs SET created_at='2000-01-01' WHERE run_id='other'")
        self.db.execute("UPDATE attempts SET output_text='１２％' WHERE request_id=7")
        self.db.execute("DELETE FROM attempts WHERE request_id=8")
        app = self.local()
        app.sidebar.selectbox[-1].select(1).run()
        app.sidebar.selectbox[3].select("math").run()
        app.sidebar.selectbox[4].select("zh").run()
        app.button(key="cell_zh_math").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.selectbox[1].value, 5)
        group = " ".join(t.value for t in app.expander[0].text)
        for text in ("#5", "#6", "#7", "#8", "１２％", "待完成"):
            self.assertIn(text, group)
        self.assertNotIn("#189", group)
        self.assertEqual(app.metric[0].value, "10.0%")
        app.button[0].click().run()
        self.assertEqual([x.value for x in app.sidebar.selectbox[3:]], ["math", "zh", "全部", 1])
        app.button(key="cell_zh_math").click().run()
        app.sidebar.selectbox[1].select("other").run()
        self.assertFalse(app.exception)
        self.assertTrue(app.button(key="cell_zh_math"))
        self.assertFalse(app.expander)
        self.assertNotIn("１２％", str(app))

    def test_review_and_paired_evidence(self):
        report.review(self.db, "demo", 162, "en", True, "-4", "一审")
        report.review(self.db, "demo", 162, "en", False, "-4", "仅有数值")
        app = self.local()
        app.sidebar.selectbox[2].select("switch").run()
        app.sidebar.selectbox[-1].select(1).run()
        app.sidebar.selectbox[-2].select("en").run()
        app.button(key="cell_zh_math").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.selectbox[1].value, 162)
        decision = json.loads(app.json[0].value)
        self.assertEqual(decision["自动判定"]["language"], "unknown")
        self.assertFalse(decision["判定"]["compliant"])
        self.assertEqual([r["reason"] for r in decision["人工复核"]], ["一审", "仅有数值"])
        pairs = " ".join(t.value for t in app.expander[1].text)
        self.assertIn("#161", pairs)
        self.assertIn("#162", pairs)
        self.assertNotIn("#163", pairs)
        app.sidebar.selectbox[2].select("mixed").run()
        app.button(key="cell_mixed_math").click().run()
        self.assertFalse(app.exception)
        self.assertIn("#177", " ".join(t.value for t in app.expander[1].text))

    def test_rendered_download_matches_sql_and_report(self):
        from unittest.mock import patch
        from streamlit.delta_generator import DeltaGenerator
        captured = []
        original = DeltaGenerator.download_button

        def download(widget, label, data, *args, **kwargs):
            captured.append(json.loads(data))
            return original(widget, label, data, *args, **kwargs)

        self.db.execute("CREATE TEMP TABLE answers(qid PRIMARY KEY, expected TEXT)")
        self.db.executemany("INSERT INTO answers VALUES (?, ?)", [
            (s.question_id, str(s.reference["value"]) + "%") for s in load_baseline()
            if s.task == "math" and s.input_language == "zh"])
        result = report.build(self.db, "demo")
        with patch.object(DeltaGenerator, "download_button", download):
            app = self.local()
            app.sidebar.selectbox[-1].select(1).run()
            for source in ["zh", "fr"]:
                app.button(key=f"cell_{source}_math").click().run()
                self.assertFalse(app.exception)
                rows = list(self.db.execute("""
                    SELECT request_id, output_text=expected FROM final_results
                    JOIN answers ON question_id=qid
                    WHERE run_id='demo' AND status='ok' AND mode='base' AND round_no=1 AND input_language=?
                """, (source,)))
                ids = {r[0] for r in rows}
                totals = (sum(r[1] for r in rows), len(rows))
                self.assertEqual(totals, (1, 10))
                records = [r for r in result["cases"] if r["request_id"] in ids]
                self.assertEqual((sum(r["correct"] for r in records), len(records)), totals)
                self.assertEqual(app.metric[0].value, "10.0%")
                self.assertEqual(app.caption[0].value, "1 / 10")
                data = captured[-1]
                self.assertEqual({r["request_id"] for r in data["cases"]}, ids)
                self.assertEqual(data["summary"]["accuracy"]["value"], 0.1)
                self.assertEqual(data["summary"]["group_coverage"]["denominator"], 10)
                self.assertEqual(data["summary"]["consistency"]["numerator"], 10)
                app.selectbox[0].select("wrong_answer").run()
                self.assertEqual(captured[-1], data)
                app.button[0].click().run()
            app.sidebar.selectbox[2].select("switch").run()
            app.sidebar.selectbox[-1].select(1).run()
            app.sidebar.selectbox[-2].select("ja").run()
            app.button(key="cell_zh_math").click().run()
            self.assertFalse(app.exception)
            control, test, same, correct = self.db.execute("""
                SELECT c.request_id, t.request_id, c.output_text=t.output_text, t.output_text=expected
                FROM final_results t JOIN final_results c
                USING (run_id, round_no, mode, question_id, input_language)
                JOIN answers ON t.question_id=qid
                WHERE t.run_id='demo' AND t.mode='switch' AND t.round_no=1 AND t.input_language='zh'
                AND c.target_language='zh' AND t.target_language='ja' AND t.status='ok' AND c.status='ok'
            """).fetchone()
            self.assertEqual((control, test, same, correct), (161, 163, 1, 1))
            self.assertIn({"control": control, "treatment": test, "status": "same"},
                          result["comparisons"][0]["pairs"])
            self.assertEqual([m.value for m in app.metric[:5]], ["100.0%", "0.0%", "100.0%", "100.0%", "100.0%"])
            self.assertEqual([r["request_id"] for r in captured[-1]["cases"]], [test])
            self.assertEqual(captured[-1]["summary"]["agreement"]["numerator"], same)
            self.assertEqual(captured[-1]["summary"]["pair_coverage"]["denominator"], 1)

    def test_empty_failed_pending_and_retry(self):
        self.db.execute("DELETE FROM attempts")
        self.db.execute("DELETE FROM requests")
        app = self.local()
        self.assertIn("没有计划", app.info[0].value)
        self.db.execute("DELETE FROM runs")
        app = self.local()
        self.assertIn("暂无运行", app.info[0].value)
        from polybench import runner
        runner.start(self.db, "failures", runner.Config(), question="math-001")
        self.db.execute("UPDATE attempts SET output_text=NULL, status='timeout'")
        app = self.local()
        self.assertEqual(app.metric[0].value, "无数据")
        self.assertEqual(app.metric[3].value, "无数据")
        app.button(key="cell_zh_math").click().run()
        self.assertIn("请求失败", app.selectbox[0].options)
        self.db.execute("UPDATE attempts SET is_final=0 WHERE request_id=1")
        self.db.execute("""INSERT INTO attempts(request_id,attempt_no,started_at,elapsed_ms,status,
                           actual_model,output_text,is_final) VALUES (1,2,1,12,'ok','mock-v1','下降了4%。',1)""")
        self.db.execute("DELETE FROM attempts WHERE request_id=2")
        app = self.local()
        self.assertEqual([m.value for m in app.metric[:3]], ["100.0%", "0.0%", "25.0%"])
        captions = " ".join(c.value for c in app.caption)
        for value in ["待完成 1", "请求失败 2", "重试 1", "12.000 ms"]:
            self.assertIn(value, captions)
        app.button(key="cell_zh_math").click().run()
        self.assertIn("格式违规", app.selectbox[0].options)
        self.assertEqual(len(app.expander[-1].json), 2)
