import unittest
from unittest.mock import patch

from llama_index.core.schema import NodeWithScore, TextNode
from RAG import pipeline


class RetrievalTests(unittest.TestCase):
    def test_metadata_fallback_and_page_zero(self):
        item = NodeWithScore(node=TextNode(metadata={"file_path": "a.pdf", "page": 0}))
        self.assertEqual(pipeline._source_page(item), ("a.pdf", 0))

    def test_page_budget_allows_a_late_second_passage(self):
        items = [NodeWithScore(node=TextNode(metadata={"source": "x", "page": p}))
                 for p in (1, 2, 3, " 1 ", 1)]
        self.assertEqual(pipeline._select_passages(items, 2, 2), [items[0], items[1], items[3]])
        self.assertEqual(pipeline._select_passages([], 3), [])

    def test_source_table_shows_scores_and_missing_values(self):
        with patch.object(pipeline.console, "print") as output:
            pipeline._print_sources([{"text": "a\nb", "fusion_score": .75}], "Hybrid")
        table = output.call_args.args[0]
        self.assertEqual(table.row_count, 1)
        self.assertEqual([list(c.cells)[0] for c in table.columns[-3:]], ["0.7500", "-", "a b"])
