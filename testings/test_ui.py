import os
import unittest
from unittest.mock import patch

import httpx

with patch.dict(os.environ, GRADIO_ANALYTICS_ENABLED="False"):
    from server import ui


def response(data, status=200):
    return httpx.Response(status, json=data, request=httpx.Request("POST", "https://example.invalid"))


class DashboardTests(unittest.IsolatedAsyncioTestCase):
    # Give Gradio a running event loop for its locks and let unittest close it.
    @patch.dict(os.environ, GRADIO_ANALYTICS_ENABLED="False")
    async def test_dashboard_selector(self):
        demo = ui.build_ui()
        self.addCleanup(demo.close)
        radio = next(c for c in demo.config["components"] if c["type"] == "radio")
        self.assertEqual(radio["props"]["value"], "quick")
        self.assertEqual([item[1] for item in radio["props"]["choices"]], ["quick", "full"])


class InterfaceTests(unittest.TestCase):
    @patch("server.ui.httpx.delete")
    def test_clear_cache_confirmation(self, delete):
        with self.assertRaises(ui.gr.Error):
            ui.clear_cache(False)
        delete.assert_not_called()
        delete.return_value = response({"deleted": 2})
        confirmed, status = ui.clear_cache(True)
        self.assertFalse(confirmed)
        self.assertIn("Deleted 2", status)

    @patch.dict(os.environ, RAG_API_URL="http://local/")
    @patch("server.ui.httpx.post")
    def test_chat_filters_history(self, post):
        post.return_value = response({"answer": "ok"})
        history = [{"role": "system", "content": "omit"},
                   {"role": "user", "content": [{"type": "text", "text": "hi"}, {"type": "file"}]}]
        self.assertEqual(ui.chat("test", history), "ok")
        self.assertEqual(post.call_args.args[0], "http://local/chat")
        self.assertEqual(post.call_args.kwargs["json"]["history"], [{"role": "user", "content": "hi"}])

    @patch("server.ui.httpx.post")
    def test_request_failures(self, post):
        for fn, args in [(ui.chat, ("test", [])), (ui.evaluate, (True, False))]:
            for error in [httpx.ReadTimeout("slow"), httpx.ConnectError("offline")]:
                post.side_effect = error
                with self.assertRaises(ui.gr.Error):
                    fn(*args)
            post.side_effect = None
            for code in (422, 429, 502, 500):
                post.return_value = response({"detail": "failed"} if code == 422 else {}, code)
                with self.assertRaises(ui.gr.Error):
                    fn(*args)

    @patch("server.ui.httpx.post")
    def test_full_report_and_live_summary(self, post):
        score = dict(hit=1, recall=.75, top1=.5, mrr=.8, ndcg=.9)
        lift = dict(wins=2, ties=1, losses=1, mean_ndcg_delta=.1)
        timing = dict(p50_ms=2, p95_ms=4)
        report = dict(question_count=150, retrieval=dict(
            summary=dict(rerank_at_3=score, exact_lift_at_3=lift, paraphrase_lift_at_3=lift),
            breakdowns={"category": {"MAP": dict(count=20, rerank_at_3=score)}},
            latency_ms={"reranked": timing}),
            system=dict(cache_hit=timing, cold_cache_miss=timing, false_cache_hits=0,
                        missed_expected_hits=0, literal_braces_preserved=True),
            generation={"status": "skipped"})
        post.return_value = response(report)
        text, details = ui.evaluate(True, False, "full")
        self.assertEqual(post.call_args.kwargs["json"]["benchmark"], "full")
        self.assertEqual(details, report)
        for expected in ("150 questions", "MAP", "Reranked @3", "4.00 ms", "Skipped"):
            self.assertIn(expected, text)
        report["generation"] = dict(mean_faithfulness_on_claims=.8,
            mean_citation_accuracy_on_answerable=.9, citation_coverage_on_answerable=1,
            unanswerable_abstention_rate=1, answerable_abstention_rate=0, memory_passed=True)
        self.assertIn("Faithfulness — 80%", ui.summarize_evaluation(report))

    def test_hybrid_only_summary(self):
        score = dict(hit=1, recall=.75, top1=.5, mrr=.8, ndcg=.9)
        timing = dict(p50_ms=2, p95_ms=4)
        text = ui.summarize_evaluation({
            "retrieval": {"summary": {"hybrid_at_3": score},
                          "breakdowns": {"group": {"exact": dict(count=3, hybrid_at_3=score)}}},
            "system": dict(cache_hit=timing, cold_cache_miss=timing, false_cache_hits=0,
                           missed_expected_hits=0, literal_braces_preserved=True),
            "generation": {"status": "skipped"},
        })
        self.assertIn("Hybrid @3", text)
        self.assertIn("exact", text)
        self.assertNotIn("Reranked", text)
