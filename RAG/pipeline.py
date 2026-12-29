# Let type hints refer to classes before Python loads them.
from __future__ import annotations

# Read the Groq API key from the environment.
import os
# Measure how long a question takes to answer.
import time
# Build and check file and folder paths.
from pathlib import Path
# Any accepts any value. Dict and List describe collections. Optional allows a missing value.
from typing import Any, Dict, List, Optional

# Reuse recent answers until they expire or the cache fills up.
from cachetools import TTLCache
# Send the question and supporting passages to Groq for an answer.
from groq import Groq
from llama_index.core import VectorStoreIndex
from llama_index.core.llms import ChatMessage
# Keep recent conversation within a size limit.
from llama_index.core.memory import ChatMemoryBuffer
# Store chat messages in memory for the current session.
from llama_index.core.storage.chat_store import SimpleChatStore
# Turn text into numbers so we can compare the meanings of questions and passages.
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
# Print formatted output in the terminal.
from rich.console import Console
# Display headings, lists and emphasis in answers.
from rich.markdown import Markdown
# Draw a box around an answer.
from rich.panel import Panel
# Arrange sources and relevance scores in columns.
from rich.table import Table
# Load local settings such as the API key from the .env file.
from dotenv import load_dotenv

# Delegate document loading, ranking and answer preparation to their own modules.
from . import prompts
from .completion import CompletionClient
from .generation import AnswerGenerator
from .ingestion import DocumentIngestor
from .reranker import COLBERT_MODEL, ColBERTRerank, _make_reranker, rerank_passages
from .retrieval import (
    BM25Retriever,
    HybridRetriever,
    _select_passages,
    _source_page as _source_page,  # Keep the existing metadata helper available to callers.
    build_keyword_index,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INDEX_DIR = PROJECT_ROOT / "rag_index"
DEFAULT_EMBEDDING = "BAAI/bge-small-en-v1.5"
TOP_K_OPTIONS = [5, 10, 15, 20]

# PyLate ColBERTv2 on six NIST questions with 80% semantic search and 20% BM25.
# Up to two passages per page. Timings use precomputed vectors and a local answer stub.
# top_k | MRR@3  | nDCG@3 | Median warm query time
#     5 | 66.67% | 60.22% | 21.45 ms
#    10 | 91.67% | 87.40% | 21.21 ms  <-- Highest MRR and nDCG on this set
#    15 | 83.33% | 83.63% | 21.64 ms
#    20 | 83.33% | 83.63% | 21.34 ms
DEFAULT_TOP_K = 10

load_dotenv(PROJECT_ROOT / ".env")
console = Console()


class RAGPipeline:
    """Prepare documents for search and answer questions using the passages found."""
    def __init__(
        self,
        system_prompt: Optional[str] = None,
        use_reranker: bool = True,
        show_reranker_comparison: bool = True,
        cache_ttl: int = 3600,
        embedding_model: str = DEFAULT_EMBEDDING,
        reranker_model: str = COLBERT_MODEL,
        top_k: int = DEFAULT_TOP_K,
        top_n_rerank: int = 3,
        max_tokens: int = 1024,
        llm_model: str = "openai/gpt-oss-120b",
        chunk_sizes: tuple[int, ...] = (1024, 512, 256),
        chunk_overlap: int = 75,
        passages_per_page: int = 2,
    ):
        """Set up the models, search limits, conversation memory and temporary answer cache."""
        self.system_prompt = prompts.system_prompt if system_prompt is None else system_prompt
        self.llm_model = llm_model
        if passages_per_page not in (1, 2):
            raise ValueError("passages_per_page must be 1 or 2")
        self.passages_per_page = passages_per_page
        self.top_k = top_k
        self.top_n_rerank = top_n_rerank
        self.max_tokens = max_tokens
        self.use_reranker = use_reranker
        self.show_reranker_comparison = show_reranker_comparison

        self.chunk_sizes = tuple(chunk_sizes)
        self.chunk_overlap = chunk_overlap
        self._embedding_model_name = embedding_model
        self._reranker_model_name = reranker_model
        self.embedding_model = HuggingFaceEmbedding(model_name=embedding_model)
        self.nodes: List[Any] = []
        self.passage_preparation_ms = 0.0
        self.vector_index: Optional[VectorStoreIndex] = None
        self.bm25_retriever: Optional[BM25Retriever] = None
        self.hybrid_retriever: Optional[HybridRetriever] = None

        self.reranker = (
            _make_reranker(model=reranker_model, top_n=top_n_rerank)
            if use_reranker
            else None
        )
        self.cache = TTLCache(maxsize=100, ttl=cache_ttl)
        self.memory = ChatMemoryBuffer.from_defaults(
            token_limit=3000,
            chat_store=SimpleChatStore(),
            chat_store_key="default",
        )
        self.client: CompletionClient = Groq(api_key=os.environ.get("GROQ_API_KEY"))

    def _prepare_passages(self) -> None:
        """Build the ColBERT token cache once per index load, before serving queries."""
        self.passage_preparation_ms = 0.0
        if isinstance(self.reranker, ColBERTRerank) and self.nodes:
            start = time.perf_counter()
            self.reranker.prepare(self.nodes, reset=True)
            self.passage_preparation_ms = (time.perf_counter() - start) * 1000

    def _build_hybrid_retriever(self) -> Optional[HybridRetriever]:
        """Give meaning-based matches 80% of the score and keyword matches 20%."""
        if self.vector_index is None or self.bm25_retriever is None:
            return None
        return HybridRetriever.from_indexes(
            self.vector_index, self.bm25_retriever, self.top_k, self.passages_per_page
        )

    def ingest(
        self,
        paths: List[str | Path],
        force: bool = False,
        index_dir: str | Path = DEFAULT_INDEX_DIR,
    ) -> None:
        """Reuse a compatible index or build one from the supplied documents. Set force=True to
        rebuild after editing the files."""
        ingestor = DocumentIngestor(
            embedding_model=self.embedding_model,
            embedding_model_name=self._embedding_model_name,
            chunk_sizes=self.chunk_sizes,
            chunk_overlap=self.chunk_overlap,
            console=console,
        )
        self.vector_index, self.nodes = ingestor.ingest(paths, force=force, index_dir=index_dir)
        self.bm25_retriever = build_keyword_index(self.nodes, self.top_k)
        self.hybrid_retriever = self._build_hybrid_retriever()
        self.cache.clear()
        self._prepare_passages()
        console.print(f"[green]Hybrid search ready with {len(self.nodes)} passages.[/]")

    @property
    def generator(self) -> AnswerGenerator:
        """Use current settings even when a caller changes the model or prompt."""
        return AnswerGenerator(self.system_prompt, self.llm_model, self.max_tokens)

    def _get_prompt_history(self):
        """Read the conversation used by both the cache key and the model."""
        return AnswerGenerator.prompt_history(self.memory)

    def _build_messages(self, question, context_text, history):
        """Expose the same prompt builder for the evaluator's formatting checks."""
        return self.generator.build_messages(question, context_text, history)

    def query(
        self, question: Optional[str] = None, use_cache: bool = True, show_sources: bool = True
    ) -> str:
        """Reuse a matching answer or search the documents and ask Groq. Save the exchange for
        follow-up questions."""

        t0 = time.perf_counter()

        cleaned_question = (prompts.user_questions if question is None else question).strip()
        if not cleaned_question:
            raise ValueError("Set a non-empty question in RAG/prompts.py or pass one to query().")

        if self.hybrid_retriever is None:
            raise RuntimeError("Pipeline has not been ingested yet. Call ingest() first.")

        history = self._get_prompt_history()
        cache_key = (
            cleaned_question.lower(),
            self._reranker_model_name if self.use_reranker else None,
            tuple((message["role"], message["content"]) for message in history),
        )

        cached = use_cache and cache_key in self.cache
        if cached:
            answer = self.cache[cache_key]
        else:
            candidates = self.hybrid_retriever.retrieve(cleaned_question)
            fusion_scores = {item.node_id: item.score for item in candidates}
            reranked = self.use_reranker and self.reranker is not None and bool(candidates)
            if reranked:
                candidates = rerank_passages(
                    self.reranker, cleaned_question, candidates, self.passages_per_page
                )
            pages = _select_passages(candidates, self.top_n_rerank if reranked else self.top_k)
            generator = self.generator
            context, rows = generator.build_context(pages, fusion_scores, reranked, show_sources)
            if show_sources:
                _print_sources(docs=rows, method="Hybrid + Reranker" if reranked else "Hybrid")
            answer = generator.generate(self.client, cleaned_question, context, history)
            if use_cache:
                self.cache[cache_key] = answer

        # A cached answer is still part of the conversation.
        self.memory.put(ChatMessage(role="user", content=cleaned_question))
        self.memory.put(ChatMessage(role="assistant", content=answer))
        console.print(Panel(Markdown(answer), title="Answer (Cached)" if cached else "Answer"))
        console.print(f"[dim]Response time: {time.perf_counter() - t0:.2f}s[/]")
        return answer

    def enable_reranker(self, model: Optional[str] = None) -> None:
        """Turn on a second review of search results, loading a new model only when needed."""
        if model is None:
            model = self._reranker_model_name
        if self.reranker is None or self._reranker_model_name != model:
            self.reranker = _make_reranker(
                model=model,
                top_n=self.top_n_rerank,
            )
            self._reranker_model_name = model
            self._prepare_passages()
        self.use_reranker = True
        console.print("[green]Reranker ENABLED[/]")

    def disable_reranker(self) -> None:
        """Use the combined search ranking directly and keep the review model available for
        later."""
        self.use_reranker = False
        console.print("[yellow]Reranker DISABLED[/]")

    def compare_reranker(
        self,
        question: str,
        model: Optional[str] = None,
    ) -> None:
        """Show answers with and without the second review, then restore the previous model and
        setting."""
        previous_setting = self.use_reranker
        previous_reranker = self.reranker
        previous_model = self._reranker_model_name
        previous_preparation_ms = self.passage_preparation_ms
        try:
            console.rule("[bold]Without Reranker[/]")
            self.disable_reranker()
            answer_no_rerank = self.query(question, use_cache=False)
            console.print(
                Panel(Markdown(answer_no_rerank), title="Answer (no reranker)",
                    border_style="yellow")
            )

            console.rule("[bold]With Reranker[/]")
            self.enable_reranker(model=model)
            answer_reranked = self.query(question, use_cache=False)
            console.print(
                Panel(Markdown(answer_reranked), title="Answer (with reranker)",
                    border_style="green")
            )
        finally:
            self.use_reranker = previous_setting
            self.reranker = previous_reranker
            self._reranker_model_name = previous_model
            self.passage_preparation_ms = previous_preparation_ms


def _print_sources(docs: List[Dict[str, Any]], method: str) -> None:
    """Show where each passage came from and how it scored before and after review."""
    table = Table(title=f"Retrieved Sources — {method}", show_lines=False)
    table.add_column("#", width=3)
    table.add_column("Source", width=18)
    table.add_column("Page", width=5)
    table.add_column("Words", width=6)
    table.add_column("Fusion", width=8)
    table.add_column("Rerank", width=8)
    table.add_column("Snippet", width=60)

    for i, doc in enumerate(docs, start=1):
        text = str(doc.get("text") or "").replace("\n", " ")
        fusion_score = doc.get("fusion_score")
        rerank_score = doc.get("rerank_score")

        table.add_row(
            str(i),
            str(doc.get("source", "")),
            str(doc.get("page", "-")),
            str(doc.get("word_count", "")),
            f"{fusion_score:.4f}" if isinstance(fusion_score, (int, float)) else "-",
            f"{rerank_score:.4f}" if isinstance(rerank_score, (int, float)) else "-",
            text[:120] + ("..." if len(text) > 120 else ""),
        )
    console.print(table)
