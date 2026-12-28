import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import httpx
from fastapi.testclient import TestClient
from groq import APIError, AuthenticationError

from RAG import pipeline
from server import backend


class BackendTests(unittest.TestCase):
    def setUp(self):
        self.rag = Mock()
        self.enterContext(patch.object(backend, "load_pipeline", return_value=self.rag))
        self.client = self.enterContext(TestClient(backend.app))

    def test_health_and_history_isolation(self):
        self.assertEqual(self.client.get("/health").json(), {"status": "ok"})
        self.rag.query.return_value = "result"
        response = self.client.post("/chat", json={"question": "  hello ", "history": [
            {"role": "user", "content": "prior"}]})
        self.assertEqual(response.json(), {"answer": "result"})
        self.rag.query.assert_called_once_with("hello", use_cache=False, show_sources=False)
        self.assertEqual(self.rag.memory.put.call_args.args[0].content, "prior")
        self.assertEqual(self.rag.memory.reset.call_count, 2)

    def test_validation_and_api_failures(self):
        for question in ("", "   ", "x" * 8001):
            self.assertEqual(self.client.post("/chat", json={"question": question}).status_code, 422)
        request = httpx.Request("POST", "https://example.invalid")
        for error in (APIError("failed", request, body=None),
                      AuthenticationError("key", response=httpx.Response(401, request=request), body=None)):
            self.rag.query.side_effect = error
            self.assertEqual(self.client.post("/chat", json={"question": "test"}).status_code, 502)
        self.assertEqual(self.rag.memory.reset.call_count, 4)

    @patch("server.backend.subprocess.run")
    def test_benchmark_arguments_and_live_guard(self, run):
        run.return_value = subprocess.CompletedProcess([], 0, stdout='{"ok":true}')
        for body, option in [({}, "quick"), ({"benchmark": "full", "reranker": False}, "full"),
                             ({"live": True}, "quick")]:
            self.assertEqual(self.client.post("/evaluations", json=body).json(), {"ok": True})
            cmd = run.call_args.args[0]
            self.assertEqual(cmd[cmd.index("--benchmark") + 1], option)
            self.assertEqual("--live" in cmd, body.get("live", False))
            self.assertEqual("--skip-reranker" in cmd, not body.get("reranker", True))
        for body in ({"benchmark": "full", "live": True}, {"benchmark": "bad"}):
            self.assertEqual(self.client.post("/evaluations", json=body).status_code, 422)
        self.assertEqual(run.call_count, 3)

    @patch("server.backend.subprocess.run")
    def test_busy_and_failure_paths_release_lock(self, run):
        lock = backend.app.state.evaluation_lock
        with lock:
            self.assertEqual(self.client.post("/evaluations", json={}).status_code, 409)
        run.assert_not_called()
        run.side_effect = [
            subprocess.TimeoutExpired("test", 1),
            subprocess.CompletedProcess([], 0, "bad-json"),
            subprocess.CompletedProcess([], 2, "", "AuthenticationError"),
            subprocess.CompletedProcess([], 2, "", "failure"),
        ]
        for expected in (504, 502, 502, 502):
            self.assertEqual(self.client.post("/evaluations", json={}).status_code, expected)
            self.assertFalse(lock.locked())


class StartupTests(unittest.TestCase):
    def test_saved_index_required(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(pipeline, "DEFAULT_INDEX_DIR", Path(directory)), \
                patch.object(pipeline, "RAGPipeline") as factory:
            with self.assertRaises(RuntimeError):
                backend.load_pipeline()
            for name in ("docstore.json", "nodes.pkl"):
                (Path(directory) / name).touch()
            self.assertIs(backend.load_pipeline(), factory.return_value)
            factory.return_value.ingest.assert_called_once_with([])
