import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from llama_index.core.embeddings import MockEmbedding

from RAG.ingestion import DocumentIngestor


class IngestionTests(unittest.TestCase):
    def test_force_refreshes_saved_passages(self):
        ingestor = DocumentIngestor(MockEmbedding(embed_dim=8), "mock", (512, 256), 20, Mock())
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "sample.txt"
            index = Path(folder) / "index"
            source.write_text("original content")
            ingestor.ingest([source], force=False, index_dir=index)
            source.write_text("updated content")
            for force, text in [(False, "original content"), (True, "updated content"),
                                (False, "updated content")]:
                _, nodes = ingestor.ingest([source], force=force, index_dir=index)
                self.assertEqual([node.text for node in nodes], [text])
