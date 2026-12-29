"""Score candidate passages with PyLate or an optional cross-encoder."""
from __future__ import annotations

from typing import Any

# MetadataMode selects the text used for embeddings. QueryBundle carries the question.
from llama_index.core.schema import MetadataMode, NodeWithScore, QueryBundle
# Read each candidate passage alongside the question to refine its rank.
from llama_index.postprocessor.sbert_rerank import SentenceTransformerRerank
# Keep the passage cache private when copying reranker settings.
from pydantic import BaseModel, PrivateAttr


COLBERT_MODEL = "colbert-ir/colbertv2.0"


class ColBERTRerank(BaseModel):
    """Encode each document once and compare its token vectors with each new query."""

    top_n: int
    _vectors: dict = PrivateAttr(default_factory=dict)
    _encoder: Any = PrivateAttr()

    def __init__(self, model: str, top_n: int):
        """Load the pretrained token encoder through PyLate."""
        from pylate import models

        super().__init__(top_n=top_n)
        self._encoder = models.ColBERT(
            model_name_or_path=model, query_length=32, document_length=180,
            attend_to_expansion_tokens=False,
        )

    def prepare(self, nodes, *, reset=False):
        """Cache passages by the exact text scored, including embedding metadata."""
        if reset:
            self._vectors.clear()
        texts = [n.get_content(metadata_mode=MetadataMode.EMBED) for n in nodes]
        missing = list(dict.fromkeys(t for t in texts if t not in self._vectors))
        for start in range(0, len(missing), 8):
            batch = missing[start:start + 8]
            vectors = self._encoder.encode(batch, is_query=False, show_progress_bar=False)
            self._vectors.update(zip(batch, vectors, strict=True))
        return texts

    def postprocess_nodes(self, nodes: list[NodeWithScore], *, query_bundle: QueryBundle):
        """Let PyLate score cached passages and map the ranked IDs back to their citations."""
        from pylate import rank

        if not nodes:
            return []
        texts = self.prepare([item.node for item in nodes])
        queries = self._encoder.encode(
            [query_bundle.query_str], is_query=True, show_progress_bar=False
        )
        ranked = rank.rerank(
            documents_ids=[list(range(len(nodes)))],
            queries_embeddings=queries,
            documents_embeddings=[[self._vectors[text] for text in texts]],
        )[0]
        return [
            nodes[int(hit["id"])].model_copy(update={"score": hit["score"]})
            for hit in ranked[:self.top_n]
        ]


def _make_reranker(model: str, top_n: int):
    """Use ColBERT by default and support explicit cross-encoder comparisons."""
    if model == COLBERT_MODEL:
        return ColBERTRerank(model=model, top_n=top_n)
    return SentenceTransformerRerank(model=model, top_n=top_n)


def rerank_passages(scorer, question, candidates, passages_per_page):
    """Score all alternate passages before the pipeline picks one winner per page."""
    if passages_per_page == 2:
        scorer = scorer.model_copy(update={"top_n": len(candidates)})
    return scorer.postprocess_nodes(candidates, query_bundle=QueryBundle(query_str=question))
