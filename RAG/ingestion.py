"""Build or reopen a trusted local document index."""
from __future__ import annotations

import json
import pickle
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

# SimpleDirectoryReader reads the files. StorageContext manages saved index data.
# VectorStoreIndex makes passages searchable by meaning. load_index_from_storage reopens a
# saved index.
from llama_index.core import (
    SimpleDirectoryReader,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
# HierarchicalNodeParser splits documents into progressively smaller sections. get_leaf_nodes
# selects the passages at the finest level.
from llama_index.core.node_parser import (
    HierarchicalNodeParser,
    get_leaf_nodes,
)
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.schema import BaseNode
from rich.console import Console

from .config import PROJECT_ROOT


def original_files(docstore: Path, saved_paths) -> list[Path]:
    """Recover the entire source list from a trusted index, including pre-manifest indexes."""
    if saved_paths is None:
        try:
            refs = json.loads(docstore.read_text(encoding="utf-8"))["docstore/ref_doc_info"]
            saved_paths = [ref["metadata"]["file_path"] for ref in refs.values()]
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return []
    if not isinstance(saved_paths, list) or not all(isinstance(p, str) and p for p in saved_paths):
        return []
    files = []
    for raw in dict.fromkeys(saved_paths):
        path = Path(raw).expanduser()
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        if not path.is_file():
            raise ValueError(f"Missing original file {path}. Restore it or supply all files to ingest(paths, force=True).")
        files.append(path)
    return files


@dataclass
class DocumentIngestor:
    """Keep the embedding and chunk settings together when checking saved indexes."""

    embedding_model: BaseEmbedding
    embedding_model_name: str
    chunk_sizes: tuple[int, ...]
    chunk_overlap: int
    console: Console

    def ingest(
        self, paths: Sequence[str | Path], *, force: bool, index_dir: str | Path,
    ) -> tuple[VectorStoreIndex, list[BaseNode]]:
        """Return matching vectors and passages, rebuilding incompatible indexes from files."""
        if not self.chunk_sizes or not 0 <= self.chunk_overlap < min(self.chunk_sizes):
            raise ValueError("Chunk overlap must be nonnegative and smaller than every chunk size.")
        index_path = Path(index_dir).expanduser()
        vector_meta_file = index_path / "docstore.json"
        nodes_file = index_path / "nodes.pkl"

        config_file = index_path / "index_config.json"
        config = {
            "embedding_model": self.embedding_model_name,
            "chunk_sizes": list(self.chunk_sizes),
            "chunk_overlap": self.chunk_overlap,
        }
        saved_config = None
        if not force and vector_meta_file.is_file() and nodes_file.is_file():
            try:
                saved_config = json.loads(config_file.read_text(encoding="utf-8"))
            except (FileNotFoundError, ValueError):
                pass  # Legacy or incomplete index. Rebuild from the original files.

        sources = saved_config.pop("sources", None) if isinstance(saved_config, dict) else None
        # Older indexes may explicitly label the standard hierarchical format.
        if isinstance(saved_config, dict) and saved_config.get("chunk_strategy") == "hierarchical":
            del saved_config["chunk_strategy"]
        if saved_config == config:
            self.console.print("[yellow]Loading existing index from disk...[/]")
            storage_context = StorageContext.from_defaults(persist_dir=str(index_path))
            loaded = load_index_from_storage(
                storage_context,
                embed_model=self.embedding_model,
            )
            vector_index = cast(VectorStoreIndex, loaded)

            with open(nodes_file, "rb") as f:
                nodes = pickle.load(f)

            return vector_index, nodes

        if not paths and not force:
            paths = original_files(vector_meta_file, sources)
            if paths:
                self.console.print("[yellow]Index settings changed. Rebuilding from original files.[/]")
        if not paths:
            raise ValueError(
                f"Cannot reuse index at {index_path}. Rebuild with the original files "
                "using ingest(paths, force=True, index_dir=...) and matching embedding and chunk settings."
            )

        # Read and split the original files when the saved index cannot be reused.
        self.console.print(f"[cyan]Ingesting {len(paths)} file(s) with recursive chunking...[/]")
        input_files = [Path(path).expanduser().resolve() for path in paths]
        docs = SimpleDirectoryReader(input_files=input_files, recursive=True, raise_on_error=True).load_data()

        node_parser = HierarchicalNodeParser.from_defaults(
            chunk_sizes=list(self.chunk_sizes),
            chunk_overlap=self.chunk_overlap,
        )
        nodes = get_leaf_nodes(node_parser.get_nodes_from_documents(docs))
        self.console.print(f"[cyan]Total recursive leaf chunks: {len(nodes)}[/]")

        vector_index = VectorStoreIndex(
            nodes,
            embed_model=self.embedding_model,
            show_progress=True,
        )

        # Write the configuration last so interrupted writes cannot look reusable.
        index_path.mkdir(parents=True, exist_ok=True)
        config_file.unlink(missing_ok=True)
        vector_index.storage_context.persist(persist_dir=str(index_path))
        with open(nodes_file, "wb") as f:
            pickle.dump(nodes, f)
        config["sources"] = [str(path) for path in input_files]
        config_file.write_text(json.dumps(config, indent=2), encoding="utf-8")

        return vector_index, nodes
