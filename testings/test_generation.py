import unittest

from llama_index.core.schema import NodeWithScore, TextNode

from RAG.eval import CompletionRecorder
from RAG.generation import AnswerGenerator


class GenerationTests(unittest.TestCase):
    def test_context_and_source_table_share_citations(self):
        item = NodeWithScore(node=TextNode(text=" evidence ", metadata={
            "source_file": "guide.pdf", "page_number": 0,
        }), score=.9)
        context, rows = AnswerGenerator.build_context([item], {item.node_id: .4}, True, True)
        self.assertEqual(context, "[Chunk 1] [Source: guide.pdf, Page: 0]\nevidence")
        self.assertEqual(rows[0]["page"], 0)
        self.assertEqual(rows[0]["fusion_score"], .4)
        self.assertEqual(rows[0]["rerank_score"], .9)
        self.assertEqual(AnswerGenerator.build_context([item], {}, False, False), (context, []))

    def test_client_is_selected_for_each_call(self):
        generator = AnswerGenerator("Use evidence", "fixture", 128)
        history = [{"role": "user", "content": "previous"}]
        for client in (CompletionRecorder(), CompletionRecorder()):
            self.assertEqual(generator.generate(client, "why?", "facts", history), "Local completion 1")
            messages = client.requests[0]
            self.assertEqual(messages[0]["content"], "Use evidence")
            self.assertEqual(messages[1], history[0])
            self.assertIn("facts", messages[-1]["content"])
