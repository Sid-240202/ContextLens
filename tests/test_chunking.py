import unittest

from llama_index.core import Document
from llama_index.core.node_parser import HierarchicalNodeParser
from llama_index.core.utils import get_tokenizer

from RAG.chunking import requirement_nodes


class RequirementChunksTest(unittest.TestCase):
    def test_boundaries_continuations_and_citations(self):
        metadata = {"file_name": "sample.pdf", "page_label": "24"}
        document = Document(metadata=metadata, text=(
            "Systems are deployed in real-time.\n"
            "GOVERN 5.1: Risks for de-\nployed real-\ntime systems. " +
            "Review feedback. " * 60 +
            "\nGOVERN 5.2: Consult stakeholders.\nCategories Subcategories\nNarrative continues."
        ))
        nodes = requirement_nodes([document], HierarchicalNodeParser.from_defaults(), 40, 5)
        parts = [n.text for n in nodes if n.text.startswith("GOVERN 5.1:")]
        self.assertGreater(len(parts), 1)
        self.assertIn("deployed real-time", parts[0])
        self.assertTrue(all(len(get_tokenizer()(p)) <= 40 for p in parts))
        self.assertIn("GOVERN 5.2: Consult stakeholders.", [n.text for n in nodes])
        self.assertIn("Narrative continues.", nodes[-1].text)
        self.assertTrue(all(n.metadata == metadata for n in nodes))
