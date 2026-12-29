"""Build or reopen a trusted local document index."""
from __future__ import annotations

import json
import pickle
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


@dataclass
class DocumentIngestor:
    """Keep the embedding and chunk settings together when checking saved indexes."""

    embedding_model: BaseEmbedding
    embedding_model_name: str
    chunk_sizes: tuple[int, ...]
    chunk_overlap: int
    console: Console

    def ingest(
        self, paths: list[str | Path], *, force: bool, index_dir: str | Path,
    ) -> tuple[VectorStoreIndex, list[BaseNode]]:
        """Return matching vectors and passages, rebuilding incompatible indexes from files."""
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

        if not paths:
            raise ValueError(
                f"Cannot reuse index at {index_path}. Rebuild with the original files "
                "using ingest(paths, force=True, index_dir=...) and matching embedding and chunk settings."
            )

        # Read and split the original files when the saved index cannot be reused.
        self.console.print(f"[cyan]Ingesting {len(paths)} file(s) with recursive chunking...[/]")
        input_files = [Path(path).expanduser() for path in paths]
        docs = SimpleDirectoryReader(input_files=input_files, recursive=True).load_data()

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
        config_file.write_text(json.dumps(config, indent=2), encoding="utf-8")

        return vector_index, nodes
