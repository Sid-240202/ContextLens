import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from llama_index.core.embeddings import MockEmbedding
from llama_index.core.schema import NodeWithScore, TextNode

from RAG import pipeline, reranker


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(pipeline, "gemini_client"))
        self.enterContext(patch.object(pipeline, "console"))
        self.enterContext(patch.object(pipeline, "HuggingFaceEmbedding",
                                       return_value=MockEmbedding(embed_dim=8)))

    def test_page_selection_before_cutoff(self):
        def hit(text, score, **metadata):
            return NodeWithScore(node=TextNode(text=text, metadata=metadata), score=score)

        rag = pipeline.RAGPipeline(use_reranker=False, top_k=4, passages_per_page=1)
        rag.vector_index = Mock()
        rag.vector_index.as_retriever.return_value.retrieve.return_value = [
            hit("best", 10, file_name="a", page_label="9"),
            hit("duplicate", 9, source="a", page=9),
            hit("other file", 8, file_name="b", page=9),
            hit("unknown one", 7, file_name="a"),
        ]
        rag.bm25_retriever = Mock()
        rag.bm25_retriever.retrieve.return_value = [
            hit("another duplicate", 2, source="a", page=9),
            hit("unknown two", 1, file_name="a"),
        ]
        results = rag._build_hybrid_retriever().retrieve("question")
        self.assertEqual([item.node.text for item in results],
                         ["best", "other file", "unknown one", "unknown two"])

    def test_reranker_identity_survives_comparison(self):
        with patch.object(reranker, "SentenceTransformerRerank", side_effect=lambda **kw: object()) as factory:
            rag = pipeline.RAGPipeline(use_reranker=False, reranker_model="first")
            rag.enable_reranker()
            factory.assert_called_once_with(model="first", top_n=rag.top_n_rerank)
            original = rag.reranker
            with patch.object(rag, "query", return_value="answer"):
                rag.compare_reranker("question", model="second")
            rag.enable_reranker("first")
            self.assertIs(rag.reranker, original)
            rag.enable_reranker("second")
            self.assertIsNot(rag.reranker, original)
            self.assertEqual(factory.call_count, 3)

    def test_index_compatibility(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "sample.txt"
            source.write_text("A sample document about risk management.")
            index = Path(directory) / "index"
            settings = dict(use_reranker=False, top_k=1)
            rag = pipeline.RAGPipeline(**settings)
            rag.ingest([source], index_dir=index)
            config = index / "index_config.json"
            legacy = json.loads(config.read_text())
            legacy["chunk_strategy"] = "hierarchical"
            config.write_text(json.dumps(legacy))
            rag.ingest([], index_dir=index)
            self.assertTrue(rag.nodes)
            for change in ({"chunk_sizes": (512, 256)}, {"chunk_overlap": 20},
                           {"embedding_model": "other"}):
                settings.update(change)
                rag = pipeline.RAGPipeline(**settings)
                rag.ingest([], index_dir=index)
                saved = json.loads(config.read_text())
                self.assertEqual(saved["sources"], [str(source.resolve())])
                self.assertEqual(saved["chunk_sizes"], list(rag.chunk_sizes))
                self.assertEqual(saved["chunk_overlap"], rag.chunk_overlap)
                self.assertEqual(saved["embedding_model"], rag._embedding_model_name)
                rag.ingest([], index_dir=index)

            for invalid in (None, "{"):
                if invalid is None:
                    config.unlink()
                else:
                    config.write_text(invalid)
                rag.ingest([], index_dir=index)
                saved = json.loads(config.read_text())
                self.assertEqual(saved["sources"], [str(source.resolve())])
                self.assertEqual(saved["chunk_sizes"], list(rag.chunk_sizes))
                self.assertEqual(saved["chunk_overlap"], rag.chunk_overlap)
                self.assertEqual(saved["embedding_model"], rag._embedding_model_name)
            with self.assertRaisesRegex(ValueError, "force=True"):
                rag.ingest([], index_dir=index, force=True)

    def test_two_passages_compete_for_one_final_slot(self):
        from RAG.eval import CompletionRecorder

        rag = pipeline.RAGPipeline(use_reranker=False,
                                   top_k=3, top_n_rerank=2)
        rag.client = CompletionRecorder()
        items = [
            NodeWithScore(node=TextNode(text=text, metadata={"source": "a", "page": page}),
                          score=score)
            for page, text, score in [(1, "first", .9), (1, "winner", .8),
                                      (1, "third", .7), (2, "next", .6), (3, "last", .5)]
        ]
        candidates = pipeline._select_passages(items, 3, 2)
        self.assertEqual([n.node.text for n in candidates], ["first", "winner", "next", "last"])
        rag.hybrid_retriever = Mock()
        rag.hybrid_retriever.retrieve.return_value = candidates
        rag.use_reranker = True
        rag.reranker = Mock()
        scorer = rag.reranker.model_copy.return_value
        scorer.postprocess_nodes.return_value = [items[1], items[0], items[3], items[4]]
        with patch.object(pipeline, "_print_sources") as sources:
            rag.query("question", use_cache=False)
        rag.reranker.model_copy.assert_called_once_with(update={"top_n": 4})
        self.assertEqual([row["text"] for row in sources.call_args.kwargs["docs"]],
                         ["winner", "next"])

    def test_invalid_inputs_and_uninitialised_search(self):
        with self.assertRaises(ValueError):
            pipeline.RAGPipeline(passages_per_page=0)
        rag = pipeline.RAGPipeline(use_reranker=False)
        self.assertIsNone(rag._build_hybrid_retriever())
        with self.assertRaises(ValueError):
            rag.query("  ")
        with self.assertRaises(RuntimeError):
            rag.query("question")

    def test_history_prompt_and_empty_results(self):
        from RAG.eval import CompletionRecorder

        rag = pipeline.RAGPipeline(use_reranker=False, system_prompt="instructions")
        rag.client = CompletionRecorder()
        rag.hybrid_retriever = Mock()
        rag.hybrid_retriever.retrieve.return_value = []
        rag.memory.put(pipeline.ChatMessage(role="user", content="prior"))
        rag.query("follow-up", show_sources=False)
        messages = rag.client.requests[-1]
        self.assertEqual(messages[0]["content"], "instructions")
        self.assertEqual(messages[1]["content"], "prior")
        self.assertIn("No relevant context found", messages[-1]["content"])

    def test_comparison_restores_state_on_error(self):
        rag = pipeline.RAGPipeline(use_reranker=False)
        with patch.object(reranker, "SentenceTransformerRerank"), \
                patch.object(rag, "query", side_effect=["one", RuntimeError("failed")]):
            with self.assertRaises(RuntimeError):
                rag.compare_reranker("test", model="alternate")
        self.assertFalse(rag.use_reranker)
        self.assertIsNone(rag.reranker)
        self.assertEqual(rag._reranker_model_name, pipeline.COLBERT_MODEL)

    def test_history_skips_empty_messages_and_normalises_unknown_roles(self):
        rag = pipeline.RAGPipeline(use_reranker=False)
        rag.memory = Mock()
        rag.memory.get.return_value = [
            pipeline.ChatMessage(role="assistant", content=""),
            pipeline.ChatMessage(role="tool", content="detail"),
        ]
        self.assertEqual(rag._get_prompt_history(), [{"role": "user", "content": "detail"}])

    def test_single_passage_reranking_without_metadata_or_text(self):
        from RAG.eval import CompletionRecorder

        rag = pipeline.RAGPipeline(use_reranker=False, passages_per_page=1)
        rag.client = CompletionRecorder()
        item = NodeWithScore(node=TextNode(text=" "))
        rag.hybrid_retriever = Mock()
        rag.hybrid_retriever.retrieve.return_value = [item]
        rag.reranker = Mock()
        rag.reranker.postprocess_nodes.return_value = [item]
        rag.use_reranker = True
        with patch.object(pipeline, "_print_sources") as sources:
            rag.query("test", use_cache=False)
        rag.reranker.model_copy.assert_not_called()
        row = sources.call_args.kwargs["docs"][0]
        self.assertEqual((row["source"], row["page"]), ("N/A", "-"))
        self.assertIn("No relevant context found", rag.client.requests[0][-1]["content"])
