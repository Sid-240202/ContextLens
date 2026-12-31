"""Exercise the real SDK against local synthetic Gemini responses."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from openai import RateLimitError

from RAG.completion import gemini_client
from RAG.evaluation_budget import EvaluationBudget


def reply(request):
    payload = json.loads(request.read())
    text = "An answer"
    if "response_format" in payload:
        text = json.dumps(dict(relevance=.9, faithfulness=1, citation_accuracy=.75))
    return httpx.Response(200, json={
        "id": "fixture", "model": "model", "created": 0, "object": "chat.completion",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
    })


class BudgetTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, GEMINI_API_KEY="private-key"))
        self.send = self.enterContext(patch.object(httpx.HTTPTransport, "handle_request", side_effect=reply))
        self.sleep = self.enterContext(patch("RAG.evaluation_budget.time.sleep"))

    def ask(self, budget, text="same"):
        with gemini_client(budget=budget) as client:
            return client.chat.completions.create(model="model", messages=[{"role": "user", "content": text}])

    def test_resume_across_runs_and_changed_prompt(self):
        budget = EvaluationBudget(self.folder, 1, 5)
        self.ask(budget)
        self.ask(budget)
        with self.assertRaises(RateLimitError):
            self.ask(budget, "different")
        self.assertEqual(budget.usage["requests"], 1)
        self.assertEqual(budget.usage["cache_hits"], 1)
        self.assertEqual(budget.usage["total_tokens"], 110)
        resumed = EvaluationBudget(self.folder, 1, 5)
        self.ask(resumed)
        self.ask(resumed, "different")
        self.assertEqual(self.send.call_count, 2)
        self.assertEqual(resumed.usage["cache_hits"], 1)
        for path in self.folder.iterdir():
            self.assertNotIn("private-key", path.read_text())

    def test_retry_after_obeys_cap_and_pacing(self):
        budget = EvaluationBudget(self.folder, 2, 5)
        self.send.side_effect = [httpx.Response(429, headers={"Retry-After": "15"}),
                                 reply(httpx.Request("POST", "https://example.org", json={}))]
        self.ask(budget)
        self.assertEqual(budget.usage["requests"], 2)
        self.assertGreater(self.sleep.call_args.args[0], 14)
        with self.assertRaises(RateLimitError):
            self.ask(budget, "different")
        self.assertEqual(self.send.call_count, 2)

    def test_quota_stops_all_clients(self):
        budget = EvaluationBudget(self.folder, 12, 5)
        self.send.side_effect = [httpx.Response(429)]
        for _ in range(2):
            with self.assertRaises(RateLimitError):
                self.ask(budget)
        self.assertIn("quota", budget.paused)
        self.assertEqual(self.send.call_count, 1)

    def test_deadline_prevents_network_call(self):
        budget = EvaluationBudget(self.folder, 12, 5, deadline=1)
        with self.assertRaises(RateLimitError):
            self.ask(budget)
        self.send.assert_not_called()
