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

    def test_missing_source_does_not_replace_multi_file_index(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            index = root / "index"
            sources = [root / "one.txt", root / "two.txt"]
            for source in sources:
                source.write_text(source.name)
            ingestor = DocumentIngestor(MockEmbedding(embed_dim=8), "mock", (512, 256), 20, Mock())
            ingestor.ingest(sources, force=False, index_dir=index)
            before = {p.name: p.read_bytes() for p in index.iterdir() if p.is_file()}
            sources[1].unlink()
            ingestor.chunk_overlap = 40
            with self.assertRaisesRegex(ValueError, "two.txt"):
                ingestor.ingest([], force=False, index_dir=index)
            self.assertEqual(before, {p.name: p.read_bytes() for p in index.iterdir() if p.is_file()})

    def test_invalid_overlap_rejected_before_loading(self):
        ingestor = DocumentIngestor(MockEmbedding(embed_dim=8), "mock", (512, 128), 128, Mock())
        with self.assertRaisesRegex(ValueError, "overlap"):
            ingestor.ingest([], force=False, index_dir="unused")
