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

    def test_metadata_precedence_preserves_zero_and_skips_blanks(self):
        for fields, expected in [
            ({"page_label": 0, "page_number": 5}, 0),
            ({"page_label": " ", "page_number": 0, "page": 7}, 0),
            ({"page_label": "ii", "page_number": 3}, "ii"),
            ({"page_number": None, "page": 4}, 4),
            ({"page_label": "", "page_number": "  "}, None),
        ]:
            with self.subTest(fields=fields):
                item = NodeWithScore(node=TextNode(metadata={"source_file": "b.pdf", **fields}))
                self.assertEqual(pipeline._source_page(item), ("b.pdf", expected))

    def test_same_page_under_different_metadata_names(self):
        items = [NodeWithScore(node=TextNode(metadata=fields)) for fields in (
            {"file_name": "a.pdf", "page_label": "0"},
            {"source_file": "a.pdf", "page_number": 0},
            {"source_file": "b.pdf", "page_number": 0},
        )]
        self.assertEqual(pipeline._select_passages(items, 2), [items[0], items[2]])
