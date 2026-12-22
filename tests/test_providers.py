import io
import json
import os
import socket
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from polybench import cli, providers, runner, storage
from polybench.baseline import load_baseline
from polybench.runner import Config


def response(data, status=200):
    obj = Mock(status=status)
    obj.read.return_value = json.dumps(data).encode("utf-8")
    return obj


class ProviderTests(unittest.TestCase):
    def setUp(self):
        self.key = "test-secret-never-persist"
        env = patch.dict(os.environ, OPENAI_API_KEY=self.key)
        env.start()
        self.addCleanup(env.stop)
        self.config = Config(provider="openai", model="test-version", rpm=60, timeout=7)

    @patch("polybench.providers.http.client.HTTPSConnection")
    def test_remote_payload_and_missing_usage(self, https):
        client = https.return_value
        client.getresponse.return_value = response({
            "model": "test-version-resolved",
            "choices": [{"message": {"content": "−4 %"}}],
        })
        _, call = providers.connect(self.config)
        sample = load_baseline()[0]
        result = call(sample.request_text)
        self.assertEqual(result, providers.Reply("ok", "−4 %", "test-version-resolved",
                                                 http_status=200))
        https.assert_called_once_with("api.openai.com", timeout=7)
        method, path, body, headers = client.request.call_args.args
        self.assertEqual((method, path), ("POST", "/v1/chat/completions"))
        self.assertEqual(headers["Authorization"], "Bearer " + self.key)
        self.assertEqual(json.loads(body), {
            "model": "test-version", "temperature": 0, "max_completion_tokens": 128,
            "messages": [{"role": "user", "content": sample.prompt + "\n" + sample.instruction}],
        })
        client.close.assert_called_once()

    @patch("polybench.providers.http.client.HTTPConnection")
    def test_local_version_and_usage(self, http):
        client = http.return_value
        model = "local:version"
        client.getresponse.side_effect = [
            response({"models": [{"name": model, "digest": "a" * 64}]}),
            response({"model": model, "message": {"content": "A7"}, "done": True,
                      "prompt_eval_count": 21, "eval_count": 2, "done_reason": "length"}),
        ]
        digest, call = providers.connect(Config(provider="ollama", model=model, rpm=60))
        self.assertEqual(digest, "a" * 64)
        self.assertEqual(call("question"), providers.Reply("ok", "A7", model, 21, 2, 200, "length"))
        http.assert_called_with("127.0.0.1", 11434, timeout=30)
        method, path, body, headers = client.request.call_args.args
        self.assertEqual((method, path), ("POST", "/api/chat"))
        self.assertNotIn("Authorization", headers)
        self.assertEqual(json.loads(body), {
            "model": model, "stream": False, "options": {"temperature": 0, "num_predict": 128},
            "messages": [{"role": "user", "content": "question"}],
        })

    @patch("polybench.providers.http.client.HTTPSConnection")
    def test_http_failures_and_corrupt_responses(self, https):
        client = https.return_value
        _, call = providers.connect(self.config)
        for code, status in [(301, "http_error"), (403, "http_error"), (408, "timeout"),
                             (429, "rate_limit"), (503, "server_error")]:
            with self.subTest(code=code):
                client.getresponse.return_value = response(self.key, code)
                self.assertEqual(call("x"), providers.Reply(status, http_status=code))
                client.getresponse.return_value.read.assert_not_called()
        for raw in [b"invalid", b'{"choices":[]}', b'{"choices":null}', b'[]', b"x" * 2000001]:
            client.getresponse.return_value = response({})
            client.getresponse.return_value.read.return_value = raw
            self.assertEqual(call("x").status, "invalid_response")
        client.getresponse.side_effect = [socket.timeout(self.key), OSError(self.key)]
        self.assertEqual(call("x"), providers.Reply("timeout"))
        self.assertEqual(call("x"), providers.Reply("network_error"))

    @patch("polybench.providers.http.client.HTTPSConnection")
    def test_key_required_before_remote_calls(self, https):
        del os.environ["OPENAI_API_KEY"]
        with self.assertRaisesRegex(ValueError, "OPENAI_API_KEY"):
            providers.connect(self.config)
        https.assert_not_called()

    @patch("polybench.runner.time.sleep")
    @patch("polybench.providers.http.client.HTTPSConnection")
    def test_redaction_end_to_end(self, https, sleep):
        other = "sk-" + "synthetic-token"
        client = https.return_value
        client.getresponse.side_effect = [
            socket.timeout(self.key),
            response({"error": self.key}, 429),
            response({"model": self.key, "choices": [{"message": {
                "content": f"{self.key} Bearer unrelated-credential {other}"
            }, "finish_reason": self.key}], "usage": {"prompt_tokens": 12, "completion_tokens": 0}}),
        ]
        with TemporaryDirectory() as folder:
            database = Path(folder) / "trace.sqlite3"
            args = ["check", "--db", str(database)]
            logs = io.StringIO()
            with redirect_stdout(logs), redirect_stderr(logs):
                self.assertEqual(cli.main(["run", *args, "--provider", "openai", "--model",
                                           "test-version", "--question", "math-001", "--language",
                                           "zh", "--max-calls", "3"]), 0)
                self.assertEqual(cli.main(["export", *args]), 0)
                self.assertEqual(cli.main(["export", *args, "--attempts"]), 0)
                self.assertEqual(cli.main(["run", self.key, "--db", str(database)]), 2)
            for secret in (self.key, "unrelated-credential", other):
                self.assertNotIn(secret, logs.getvalue())
                self.assertNotIn(secret.encode(), database.read_bytes())
            self.assertIn("[REDACTED]", logs.getvalue())
            with storage.database(database) as db:
                row, = storage.results(db, "check")
                self.assertEqual(row["attempt_no"], 3)
                self.assertEqual(row["finish_reason"], "[REDACTED]")
                self.assertEqual(row["output_tokens"], 0)
                self.assertEqual(row["input_tokens"], 12)

    def test_sensitive_input_rejected_before_planning(self):
        sample = replace(load_baseline()[0], prompt=self.key)
        with patch("polybench.runner.load_baseline", return_value=[sample]), TemporaryDirectory() as d:
            with storage.database(Path(d) / "test.sqlite3", write=True) as db:
                with self.assertRaisesRegex(ValueError, "密钥"):
                    runner.start(db, "sensitive", Config())
                self.assertFalse(db.execute("SELECT 1 FROM requests").fetchone())
