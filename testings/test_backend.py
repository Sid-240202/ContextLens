import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import httpx
from fastapi.testclient import TestClient
from openai import APIError, AuthenticationError, RateLimitError

from RAG import pipeline
from server import backend


class BackendTests(unittest.TestCase):
    def setUp(self):
        self.rag = Mock()
        self.enterContext(patch.object(backend, "load_pipeline", return_value=self.rag))
        self.client = self.enterContext(TestClient(backend.app))

    def test_clear_only_evaluation_responses(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(backend, "DEFAULT_INDEX_DIR", root))
        cache = root / ".evaluation_cache"
        cache.mkdir()
        saved = cache / ("f" * 64 + ".json")
        untouched = [root / "nodes.pkl", root / "docstore.json", cache / "other.json"]
        for path in [saved, *untouched]:
            path.write_text("keep")
        url = "/evaluations/cache"
        self.assertEqual(self.client.delete(url).status_code, 422)
        with backend.app.state.evaluation_lock:
            self.assertEqual(self.client.delete(url + "?confirm=true").status_code, 409)
        self.assertTrue(saved.exists())
        self.assertEqual(self.client.delete(url + "?confirm=true").json(), {"deleted": 1})
        self.assertFalse(saved.exists())
        self.assertTrue(all(p.read_text() == "keep" for p in untouched))
        self.assertEqual(self.client.delete(url + "?confirm=true").json(), {"deleted": 0})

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
    def test_gemini_quota_errors(self, run):
        request = httpx.Request("POST", "https://example.invalid")
        self.rag.query.side_effect = RateLimitError(
            "limit", response=httpx.Response(429, request=request), body=None
        )
        run.return_value = subprocess.CompletedProcess([], 1, "", "RateLimitError: RESOURCE_EXHAUSTED")
        for path, payload in [("/chat", {"question": "question"}), ("/evaluations", {"live": True})]:
            response = self.client.post(path, json=payload)
            self.assertEqual(response.status_code, 429)
            self.assertIn("Gemini quota", response.json()["detail"])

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


class EvaluationModeTests(unittest.TestCase):
    @patch("server.backend.load_pipeline")
    @patch("server.backend.subprocess.run")
    def test_comprehensive_budget_and_pause(self, run, load):
        run.return_value = subprocess.CompletedProcess([], 3, '{"generation":{"status":"paused"}}')
        with TestClient(backend.app) as client:
            options = dict(mode="comprehensive", max_requests=7, rpm=4, token_budget=9000, use_cache=False)
            result = client.post("/evaluations", json=options)
            self.assertEqual(result.json()["generation"]["status"], "paused")
            cmd = run.call_args.args[0]
            self.assertIn("--comprehensive", cmd)
            self.assertIn("--no-cache", cmd)
            self.assertEqual(cmd[cmd.index("--max-requests") + 1], "7")
            self.assertEqual(cmd[cmd.index("--rpm") + 1], "4")
            self.assertEqual(cmd[cmd.index("--token-budget") + 1], "9000")
            for bad in ({"token_budget": 0}, {"benchmark": "full"}, {"max_requests": 0}, {"rpm": 0}):
                self.assertEqual(client.post("/evaluations", json=options | bad).status_code, 422)
            run.assert_called_once()
