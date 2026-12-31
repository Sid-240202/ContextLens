"""Exercise scoring, the evaluation CLI and live-mode logic without external requests."""

import io
import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from llama_index.core.schema import NodeWithScore, TextNode

from RAG import eval as evaluation, pipeline


def page(label, source=evaluation.PDF):
    return {"source": source, "page": label, "text": "passage"}


class ScoringTests(unittest.TestCase):
    def test_document_duplicates_and_cutoff(self):
        rows = [page("24", "other.pdf"), page(24), page("24"), page("25")]
        scores = evaluation.rank_metrics(rows, ("24", "25"), 3)
        self.assertEqual(scores["hit"], 1)
        self.assertEqual(scores["top1"], 0)
        self.assertEqual(scores["mrr"], .5)
        self.assertEqual(scores["recall"], .5)
        self.assertAlmostEqual(scores["ndcg"], 1 / (1 + math.log2(3)))
        self.assertEqual(evaluation.rank_metrics([], ("24",), 3)["ndcg"], 0)

    def test_optional_context_scores(self):
        metric = Mock()
        metric.score.return_value.value = math.nan
        case = evaluation.RETRIEVAL_CASES[0]
        scores = evaluation.score_retrieval_arm([page(1), page(2)], case, 1, {"judge": metric})
        self.assertIsNone(scores["judge"])
        metric.score.assert_called_once_with(user_input=case.question, reference=case.reference,
                                             retrieved_contexts=["passage"])
        empty = evaluation.score_retrieval_arm([], case, 3, {"judge": metric})
        self.assertEqual(empty["judge"], 0)
        self.assertEqual(metric.score.call_count, 1)

    def test_percentiles_use_sorted_samples(self):
        self.assertEqual(evaluation.latency_summary(list(range(20, 0, -1))),
                         {"samples": 20, "p50_ms": 10.5, "p95_ms": 19})


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(pipeline, "console"))
        self.enterContext(patch.object(pipeline, "HuggingFaceEmbedding"))
        with patch.object(pipeline, "gemini_client", return_value=evaluation.CompletionRecorder()):
            self.rag = pipeline.RAGPipeline(use_reranker=False)
        self.rag.hybrid_retriever = Mock()
        self.rag.hybrid_retriever.retrieve.return_value = [
            NodeWithScore(node=TextNode(text="passage", metadata={
                "file_name": evaluation.PDF, "page_label": label}), score=.9)
            for label in ("1", "2", "3", "24")
        ]
        self.rag.reranker = Mock()
        self.rag.use_reranker = True
        scorer = self.rag.reranker.model_copy.return_value
        scorer.postprocess_nodes.side_effect = lambda nodes, **kwargs: list(reversed(nodes))
        self.rows = []
        self.enterContext(patch.object(pipeline, "_print_sources",
                                      side_effect=lambda docs, method: self.rows.append(docs)))

    def test_retrieval_misses_lift_and_history(self):
        report = evaluation.evaluate_retrieval(self.rag, self.rows, False,
                                               cases=evaluation.RETRIEVAL_CASES[:1])
        self.assertEqual(report["summary"]["exact_lift_at_3"]["moved_to_first"], 1)
        self.assertEqual(report["breakdowns"]["category"]["GOVERN"]["rerank_at_3"]["mrr"], 1)
        self.assertEqual(report["misses"]["hybrid_at_3"][0]["retrieved_pages"], ["1", "2", "3"])
        self.assertTrue(report["misses"]["hybrid_at_3"][0]["candidate_hit"])
        self.assertEqual(report["misses"]["rerank_at_3"], [])
        self.assertEqual(report["latency_ms"]["reranked"]["samples"], 1)
        self.assertEqual([len(turn) for turn in self.rag.client.requests], [2, 2])

    def test_cache_isolation(self):
        report = evaluation.evaluate_system(self.rag, self.rag.client, pipeline.ChatMessage, 2)
        self.assertTrue(report["passed"])
        self.assertEqual(report["cache_hit"]["samples"], 2)
        self.assertEqual(len(self.rag.client.requests), 4)

    def stub_judges(self):
        evaluation.abstention_metric.cache_clear()
        self.addCleanup(evaluation.abstention_metric.cache_clear)
        abstain, memory = Mock(), Mock()
        abstain.score.return_value.value = "no"
        memory.score.return_value.value = "pass"
        self.enterContext(patch.dict(sys.modules, {
            "ragas.metrics": SimpleNamespace(DiscreteMetric=Mock(side_effect=[abstain, memory]))
        }))
        llm, faithfulness = Mock(), Mock()
        llm.generate.return_value = evaluation.CitationList(citations=[
            evaluation.Citation(source=evaluation.PDF, page="24", chunk=1),
            evaluation.Citation(source="wrong.pdf", page="24", chunk=1),
        ])
        faithfulness.score.return_value.value = .9
        return llm, faithfulness

    def test_judge_handles_missing_evidence(self):
        llm, faithfulness = self.stub_judges()
        llm.generate.return_value = evaluation.CitationList(citations=[])
        evaluation.abstention_metric().score.return_value.value = "yes"
        result = evaluation.judge_answer(llm, "why?", "unknown", [], [], faithfulness)
        self.assertTrue(result["abstained"])
        self.assertIsNone(result["citation_accuracy"])
        self.assertIsNone(result["faithfulness"])
        faithfulness.score.assert_not_called()

    def run_cli(self, *args, labels=None, expected_exit=0, index=None):
        with tempfile.TemporaryDirectory() as directory:
            directory = index or directory
            for name in ("docstore.json", "nodes.pkl"):
                (Path(directory) / name).touch()
            if labels is None:
                labels = {p for case in evaluation.FULL_CASES for p in case.pages}
            self.rag.nodes = [TextNode(metadata={"file_name": evaluation.PDF, "page_label": p})
                              for p in labels]
            self.rag.ingest = Mock()
            self.rag.use_reranker = "--skip-reranker" not in args
            argv = ["eval", "--index-dir", directory, "--repeats", "1", *args]
            with patch.object(sys, "argv", argv), patch("sys.stdout", io.StringIO()) as output, \
                    patch.object(pipeline, "RAGPipeline", return_value=self.rag):
                self.assertEqual(evaluation.main(), expected_exit)
            return json.loads(output.getvalue())

    def test_full_hybrid_only(self):
        report = self.run_cli("--benchmark", "full", "--skip-reranker")
        self.assertEqual(report["question_count"], 150)
        self.assertEqual(report["top_k"], pipeline.DEFAULT_TOP_K)
        self.assertEqual(report["generation"]["status"], "skipped")
        retrieval = report["retrieval"]
        self.assertEqual(len(retrieval["cases"]), 150)
        self.assertNotIn("rerank_at_3", retrieval["summary"])
        self.assertEqual(retrieval["breakdowns"]["subset"]["additional"]["count"], 144)
        self.assertEqual(retrieval["latency_ms"]["hybrid"]["samples"], 150)
        self.assertFalse(retrieval["misses"]["hybrid_at_5"][0]["candidate_hit"])

    @patch.dict(os.environ, GEMINI_API_KEY="fake")
    def test_default_six_with_mock_live_scoring(self):
        llm, faithfulness = self.stub_judges()
        metric = Mock()
        metric.score.return_value.value = .8
        libraries = {
            "openai": SimpleNamespace(OpenAI=MagicMock()),
            "ragas.llms": SimpleNamespace(llm_factory=Mock(return_value=llm)),
            "ragas.metrics.collections": SimpleNamespace(
                ContextPrecisionWithReference=Mock(return_value=metric),
                ContextRecall=Mock(return_value=metric), Faithfulness=Mock(return_value=faithfulness)),
        }
        with patch.dict(sys.modules, libraries), patch("RAG.completion.gemini_client") as factory:
            factory.return_value.__enter__.return_value = evaluation.CompletionRecorder()
            report = self.run_cli("--comprehensive")
        self.assertEqual(report["benchmark"], "quick")
        self.assertEqual(report["question_count"], 6)
        self.assertEqual(report["retrieval"]["summary"]["rerank_at_3"]["context_recall"], .8)
        generation = report["generation"]
        self.assertEqual(len(generation["answerable"]), 6)
        self.assertEqual(len(generation["unanswerable"]), len(evaluation.prompts.ABSTENTION_QUESTIONS))
        self.assertEqual(generation["mean_citation_accuracy_on_answerable"], .5)
        self.assertEqual(generation["mean_faithfulness_on_claims"], .9)
        self.assertTrue(generation["memory_passed"])

    def test_invalid_options_and_index(self):
        for args, message in [(("--top-k", "4"), "at least 5"), (("--repeats", "0"), "at least 1"),
                              (("--index-dir", "absent-index"), "trusted PDF index"),
                              (("--benchmark", "invalid"), "invalid choice")]:
            with self.subTest(args=args), patch("sys.stderr", io.StringIO()) as err:
                with self.assertRaises(SystemExit):
                    self.run_cli(*args)
                self.assertIn(message, err.getvalue())
        for labels, message in [([], "require an index"), (["24"], "Missing labelled pages")]:
            with self.subTest(labels=labels), patch("sys.stderr", io.StringIO()) as err:
                with self.assertRaises(SystemExit):
                    self.run_cli(labels=labels)
                self.assertIn(message, err.getvalue())

    @patch.dict(os.environ, GEMINI_API_KEY="fake")
    def test_tiny_token_budget_pauses_before_network(self):
        import httpx
        from server.ui import summarize_evaluation

        with patch.object(httpx.HTTPTransport, "handle_request") as send:
            report = self.run_cli("--live", "--token-budget", "10", expected_exit=3)
        send.assert_not_called()
        self.assertEqual(report["usage"]["token_budget"], 10)
        self.assertIn("Token budget too low", summarize_evaluation(report))

    @patch.dict(os.environ, GEMINI_API_KEY="fake")
    def test_six_lightweight_answers_use_twelve_requests(self):
        import httpx
        from testings.test_evaluation_budget import reply

        with patch.object(httpx.HTTPTransport, "handle_request", side_effect=reply) as send, \
                patch("RAG.evaluation_budget.time.sleep"):
            report = self.run_cli("--live")
        self.assertEqual(send.call_count, 12)
        self.assertEqual(report["usage"]["total_tokens"], 1320)
        self.assertEqual(report["generation"]["mean_relevance"], .9)
        self.assertNotIn("context_precision", report["retrieval"]["summary"]["hybrid_at_3"])

    @patch.dict(os.environ, GEMINI_API_KEY="fake")
    def test_partial_run_resumes_without_repeating_the_last_answer(self):
        import httpx
        from testings.test_evaluation_budget import reply
        from server.ui import summarize_evaluation

        with tempfile.TemporaryDirectory() as index, \
                patch.object(httpx.HTTPTransport, "handle_request", side_effect=reply) as send, \
                patch("RAG.evaluation_budget.time.sleep"):
            paused = self.run_cli("--live", "--max-requests", "3", expected_exit=3, index=index)
            self.assertEqual(paused["generation"]["status"], "paused")
            self.assertEqual(len(paused["generation"]["answerable"]), 1)
            self.assertIn("Request budget reached", summarize_evaluation(paused))
            self.assertEqual(send.call_count, 3)
            resumed = self.run_cli("--live", index=index)
            self.assertEqual(resumed["usage"]["requests"], 9)
            self.assertEqual(resumed["usage"]["cache_hits"], 3)
            self.assertIn("Relevance", summarize_evaluation(resumed))
            self.assertEqual(send.call_count, 12)
            replay = self.run_cli("--live", index=index)
            self.assertEqual(replay["usage"]["requests"], 0)
            self.assertEqual(replay["usage"]["total_tokens"], 0)
            self.assertEqual(replay["usage"]["cache_hit_ratio"], 1)
            self.assertEqual(replay["usage"]["estimated_tokens_saved"], 1320)
            self.assertEqual(resumed["usage"]["cache_hit_ratio"], .25)
            self.assertIn("Estimated tokens saved 1,320", summarize_evaluation(replay))
            self.assertEqual(replay["generation"], resumed["generation"])

    @patch.dict(os.environ, GEMINI_API_KEY="fake")
    def test_invalid_judge_result_is_not_replayed(self):
        import httpx
        from testings.test_evaluation_budget import reply

        def invalid(request):
            response = reply(request)
            data = response.json()
            data["choices"][0]["message"]["content"] = "invalid"
            return httpx.Response(200, json=data)

        with tempfile.TemporaryDirectory() as index, \
                patch.object(httpx.HTTPTransport, "handle_request", side_effect=invalid) as send, \
                patch("RAG.evaluation_budget.time.sleep"):
            paused = self.run_cli("--live", expected_exit=3, index=index)
            self.assertEqual(paused["generation"]["reason"], "Invalid judge scores.")
            send.side_effect = reply
            self.assertEqual(self.run_cli("--live", index=index)["usage"]["cache_hits"], 1)

    def test_shared_defaults_and_legacy_preset(self):
        from RAG import config
        report = self.run_cli()
        self.assertEqual(report["chunk_sizes"], list(config.CHUNK_SIZES))
        self.assertEqual(report["leaf_size"], self.rag.chunk_sizes[-1])
        self.assertEqual(report["chunk_overlap"], self.rag.chunk_overlap)
        report = self.run_cli("--leaf-size", "256", "--chunk-overlap", "75")
        self.assertEqual(report["chunk_sizes"], [1024, 512, 256])
        self.assertEqual(report["chunk_overlap"], 75)

    def test_experiment_cannot_overwrite_default_index(self):
        from RAG import config
        with tempfile.TemporaryDirectory() as folder, patch.object(config, "DEFAULT_INDEX_DIR", Path(folder)), \
                patch("sys.stderr", io.StringIO()) as err, self.assertRaises(SystemExit):
            self.run_cli("--chunk-overlap", "1", index=folder)
        self.assertIn("separate --index-dir", err.getvalue())
