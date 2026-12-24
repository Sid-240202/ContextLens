import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from llama_index.core.embeddings import MockEmbedding
from llama_index.core.schema import NodeWithScore, TextNode

from RAG import pipeline


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(pipeline, "Groq"))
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
        with patch.object(pipeline, "SentenceTransformerRerank", side_effect=lambda **kw: object()) as factory:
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
            for change in ({"chunk_sizes": (512, 256)}, {"chunk_overlap": 20},
                           {"embedding_model": "other"}):
                settings.update(change)
                rag = pipeline.RAGPipeline(**settings)
                with self.assertRaisesRegex(ValueError, "force=True"):
                    rag.ingest([], index_dir=index)
                rag.ingest([source], index_dir=index)
                rag.ingest([], index_dir=index)

            for invalid in (None, "{"):
                config = index / "index_config.json"
                if invalid is None:
                    config.unlink()
                else:
                    config.write_text(invalid)
                with self.assertRaisesRegex(ValueError, "force=True"):
                    rag.ingest([], index_dir=index)
                rag.ingest([source], index_dir=index)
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
