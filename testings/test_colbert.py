import unittest
from unittest.mock import patch

from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode
from RAG import pipeline


class ColBERTTests(unittest.TestCase):
    def setUp(self):
        model = self.enterContext(patch("pylate.models.ColBERT"))
        self.scorer = pipeline._make_reranker(pipeline.COLBERT_MODEL, 2)
        self.encode = model.return_value.encode
        self.encode.side_effect = lambda texts, **kwargs: [f"vector:{t}" for t in texts]
        self.nodes = [TextNode(text="alpha"), TextNode(text="beta")]

    def test_prepare_deduplicates_and_resets_on_new_index(self):
        self.scorer.prepare(self.nodes + self.nodes)
        self.scorer.prepare(self.nodes)
        self.encode.assert_called_once_with(["alpha", "beta"], is_query=False, show_progress_bar=False)
        self.scorer.prepare(self.nodes[:1], reset=True)
        self.assertEqual(self.scorer._vectors, {"alpha": "vector:alpha"})

    def test_map_integer_and_string_ids_to_original_nodes(self):
        items = [NodeWithScore(node=node, score=.1) for node in self.nodes]
        query = QueryBundle(query_str="test")
        with patch("pylate.rank.rerank", return_value=[[{"id": "1", "score": .9},
                                                      {"id": 0, "score": .4}]]) as rank:
            self.assertEqual(self.scorer.postprocess_nodes([], query_bundle=query), [])
            rank.assert_not_called()
            hits = self.scorer.postprocess_nodes(items, query_bundle=query)
        self.assertEqual([(h.node.text, h.score) for h in hits], [("beta", .9), ("alpha", .4)])
        self.assertEqual(items[0].score, .1)
        self.assertEqual(rank.call_args.kwargs["queries_embeddings"], ["vector:test"])
        self.assertEqual(rank.call_args.kwargs["documents_embeddings"], [["vector:alpha", "vector:beta"]])

    def test_enable_after_ingestion_prepares_existing_passages(self):
        with patch.object(pipeline, "HuggingFaceEmbedding"), patch.object(pipeline, "gemini_client"):
            rag = pipeline.RAGPipeline(use_reranker=False)
            rag.nodes = self.nodes
            rag.enable_reranker()
        self.assertEqual(len(rag.reranker._vectors), 2)
        self.assertGreaterEqual(rag.passage_preparation_ms, 0)
