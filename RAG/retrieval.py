"""Combine vector and BM25 matches and keep distinct pages."""
from __future__ import annotations

from typing import Any, List

# MockLLM prevents search from calling an external model to expand the query.
from llama_index.core.llms import MockLLM
# Combine results from multiple searches into one ranking.
from llama_index.core.retrievers import QueryFusionRetriever
# Choose how to combine scores from different searches.
from llama_index.core.retrievers.fusion_retriever import FUSION_MODES
from llama_index.core.schema import NodeWithScore
# Find passages that contain important words from the question.
from llama_index.retrievers.bm25 import BM25Retriever


def build_keyword_index(nodes, top_k):
    """Build the in-memory keyword search from new or restored passages."""
    return BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=top_k)


def _source_page(item: NodeWithScore) -> tuple[Any, Any]:
    """Find the document name and page number from available metadata."""
    metadata = item.node.metadata

    source = (
        metadata.get("file_name")
        or metadata.get("source")
        or metadata.get("file_path")
        or metadata.get("source_file")
    )

    page = next(
        (
            metadata[key]
            for key in ("page_label", "page_number", "page")
            if metadata.get(key) is not None and str(metadata[key]).strip()
        ),
        None,
    )

    return source, page


def _select_passages(ranked, page_limit, per_page=1):
    """Keep the highest scores per page without letting extra passages displace pages."""
    counts = {}
    selected = []
    for item in ranked:
        source, page = _source_page(item)
        if source and page is not None and str(page).strip():
            key = (str(source), str(page).strip())
        else:
            key = (item.node_id,)
        if key not in counts and len(counts) >= page_limit:
            continue
        if counts.get(key, 0) < per_page:
            selected.append(item)
            counts[key] = counts.get(key, 0) + 1
    return selected


class HybridRetriever(QueryFusionRetriever):
    """Reserve a place for each candidate page before adding alternate passages."""

    def __init__(self, *, page_limit, per_page, **kwargs):
        """Allow enough room for all passages when LlamaIndex trims the fused list."""
        super().__init__(similarity_top_k=page_limit * per_page, **kwargs)
        self.page_limit = page_limit
        self.per_page = per_page

    @classmethod
    def from_indexes(cls, vector_index, bm25_retriever, top_k, passages_per_page):
        """Blend semantic and keyword scores using the original question only."""
        return cls(
            retrievers=[vector_index.as_retriever(similarity_top_k=top_k), bm25_retriever],
            llm=MockLLM(),
            retriever_weights=[0.8, 0.2],
            page_limit=top_k,
            per_page=passages_per_page,
            num_queries=1,
            mode=FUSION_MODES.RELATIVE_SCORE,
            use_async=False,
        )

    def _relative_score_fusion(self, results, dist_based=False) -> List[NodeWithScore]:
        """Choose passages in descending order of combined search score."""
        ranked = super()._relative_score_fusion(results, dist_based=dist_based)
        return _select_passages(ranked, self.page_limit, self.per_page)
