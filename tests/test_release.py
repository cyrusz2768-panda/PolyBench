import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from polybench import release, report, storage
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
