# Let type hints refer to classes before Python loads them.
from __future__ import annotations

# Read saved index settings and write them back as readable text.
import json
# Read the Groq API key from the environment.
import os
# Save and restore document passages as Python objects.
import pickle
# Measure how long a question takes to answer.
import time
# Build and check file and folder paths.
from pathlib import Path
# Any accepts any value. Dict and List describe collections. Optional allows a missing value.
# cast tells type checkers what kind of index was loaded.
from typing import Any, Dict, List, Optional, cast

# Reuse recent answers until they expire or the cache fills up.
from cachetools import TTLCache
# Keep the passage cache private when copying reranker settings.
from pydantic import BaseModel, PrivateAttr
# Send the question and supporting passages to Groq for an answer.
from groq import Groq
# SimpleDirectoryReader reads the files. StorageContext manages saved index data.
# VectorStoreIndex makes passages searchable by meaning. load_index_from_storage reopens a
# saved index.
from llama_index.core import (
    SimpleDirectoryReader,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
# ChatMessage holds one chat turn. MockLLM stands in for a model because search uses just the
# original question.
from llama_index.core.llms import ChatMessage, MockLLM
# Keep recent conversation within a size limit.
from llama_index.core.memory import ChatMemoryBuffer
# HierarchicalNodeParser splits documents into progressively smaller sections. get_leaf_nodes
# selects the passages at the finest level.
from llama_index.core.node_parser import (
    HierarchicalNodeParser,
    get_leaf_nodes,
)
# Combine results from multiple searches into one ranking.
from llama_index.core.retrievers import QueryFusionRetriever
# Choose how to combine scores from different searches.
from llama_index.core.retrievers.fusion_retriever import FUSION_MODES
# NodeWithScore pairs a passage with its score. QueryBundle carries the question to the
# reranker.
from llama_index.core.schema import MetadataMode, NodeWithScore, QueryBundle
# Store chat messages in memory for the current session.
from llama_index.core.storage.chat_store import SimpleChatStore
# Turn text into numbers so we can compare the meanings of questions and passages.
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
# Read each candidate passage alongside the question to refine its rank.
from llama_index.postprocessor.sbert_rerank import SentenceTransformerRerank
# Find passages that contain important words from the question.
from llama_index.retrievers.bm25 import BM25Retriever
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

if __package__:
    # Provide the question and instructions used to build the request.
    from . import prompts
    # Describe how the pipeline asks a client for an answer.
    from .completion import CompletionClient
else:
    # Provide the question and instructions used to build the request.
    import prompts
    # Describe how the pipeline asks a client for an answer.
    from completion import CompletionClient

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


def _source_page(item: NodeWithScore) -> tuple[Any, Any]:
    """Find the document and page for a passage, allowing for different file formats."""
    metadata = item.node.metadata
    source = metadata.get("file_name") or metadata.get("source") or metadata.get("file_path")
    page = metadata.get("page_label")
    return source, metadata.get("page") if page is None else page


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


class _PageFusionRetriever(QueryFusionRetriever):
    """Reserve a place for each candidate page before adding alternate passages."""

    def __init__(self, *, page_limit, per_page, **kwargs):
        """Allow enough room for all passages when LlamaIndex trims the fused list."""
        super().__init__(similarity_top_k=page_limit * per_page, **kwargs)
        self.page_limit = page_limit
        self.per_page = per_page

    def _relative_score_fusion(self, results, dist_based=False) -> List[NodeWithScore]:
        """Choose passages in descending order of combined search score."""
        ranked = super()._relative_score_fusion(results, dist_based=dist_based)
        return _select_passages(ranked, self.page_limit, self.per_page)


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
        self.hybrid_retriever: Optional[QueryFusionRetriever] = None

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

    def _build_hybrid_retriever(self) -> Optional[QueryFusionRetriever]:
        """Give meaning-based matches 80% of the score and keyword matches 20%."""
        if self.vector_index is None or self.bm25_retriever is None:
            return None
        vector_retriever = self.vector_index.as_retriever(similarity_top_k=self.top_k)
        return _PageFusionRetriever(
            retrievers=[vector_retriever, self.bm25_retriever],
            llm=MockLLM(),
            retriever_weights=[0.8, 0.2],
            page_limit=self.top_k,
            per_page=self.passages_per_page,
            num_queries=1,
            mode=FUSION_MODES.RELATIVE_SCORE,
            use_async=False,
        )

    # ------------------------
    # INGESTION
    # ------------------------

    def ingest(
        self,
        paths: List[str | Path],
        force: bool = False,
        index_dir: str | Path = DEFAULT_INDEX_DIR,
    ) -> None:

        """Reuse a compatible index or build one from the supplied documents. Set force=True to
        rebuild after editing the files."""
        index_path = Path(index_dir).expanduser()
        vector_meta_file = index_path / "docstore.json"
        nodes_file = index_path / "nodes.pkl"

        config_file = index_path / "index_config.json"
        config = {
            "embedding_model": self._embedding_model_name,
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
            console.print("[yellow]Loading existing index from disk...[/]")
            storage_context = StorageContext.from_defaults(persist_dir=str(index_path))
            loaded = load_index_from_storage(
                storage_context,
                embed_model=self.embedding_model,
            )
            self.vector_index = cast(VectorStoreIndex, loaded)

            with open(nodes_file, "rb") as f:
                self.nodes = pickle.load(f)

            self.bm25_retriever = BM25Retriever.from_defaults(
                nodes=self.nodes,
                similarity_top_k=self.top_k,
            )
            self.hybrid_retriever = self._build_hybrid_retriever()
            self.cache.clear()
            self._prepare_passages()
            console.print(
                f"[green]Loaded {len(self.nodes)} recursive chunks from {index_path} (hybrid ready).[/]"
            )
            return

        if not paths:
            raise ValueError(
                f"Cannot reuse index at {index_path}. Rebuild with the original files "
                "using ingest(paths, force=True, index_dir=...) and matching embedding and chunk settings."
            )

        # 2. Fresh ingestion + recursive chunking
        console.print(f"[cyan]Ingesting {len(paths)} file(s) with recursive chunking...[/]")
        input_files = [Path(path).expanduser() for path in paths]
        docs = SimpleDirectoryReader(input_files=input_files, recursive=True).load_data()

        node_parser = HierarchicalNodeParser.from_defaults(
            chunk_sizes=list(self.chunk_sizes),
            chunk_overlap=self.chunk_overlap,
        )
        self.nodes = get_leaf_nodes(node_parser.get_nodes_from_documents(docs))
        console.print(f"[cyan]Total recursive leaf chunks: {len(self.nodes)}[/]")

        # 3. Build vector, BM25, and hybrid retrievers
        self.vector_index = VectorStoreIndex(
            self.nodes,
            embed_model=self.embedding_model,
            show_progress=True,
        )
        self.bm25_retriever = BM25Retriever.from_defaults(
            nodes=self.nodes,
            similarity_top_k=self.top_k,
        )
        self.hybrid_retriever = self._build_hybrid_retriever()

        self.cache.clear()
        self._prepare_passages()

        # Write the configuration last so interrupted writes cannot look reusable.
        index_path.mkdir(parents=True, exist_ok=True)
        config_file.unlink(missing_ok=True)
        self.vector_index.storage_context.persist(persist_dir=str(index_path))
        with open(nodes_file, "wb") as f:
            pickle.dump(self.nodes, f)
        config_file.write_text(json.dumps(config, indent=2), encoding="utf-8")

        console.print(
            f"[green]Indexed {len(self.nodes)} chunks and saved to {index_path} (hybrid ready).[/]"
        )


    ## ------------------------
    # QUERYING
    # ------------------------



    def _get_prompt_history(self) -> List[Dict[str, str]]:
        """Collect recent messages with speaker labels so the model can follow the conversation."""
        history: List[Dict[str, str]] = []
        for msg in self.memory.get():
            role = str(msg.role.value if hasattr(msg.role, "value") else msg.role)
            if role not in {"system", "user", "assistant"}:
                role = "user"
            if msg.content:
                history.append({"role": role, "content": msg.content})
        return history

    def _build_messages(
        self, question: str, context_text: str, history: List[Dict[str, str]]
    ) -> List[Dict[str, str]]:
        """Combine the instructions, conversation, supporting passages and question in reading
        order."""
        return [
            {"role": "system", "content": self.system_prompt},
            *history,
            {
                "role": "user",
                "content": prompts.user_prompt.format(context=context_text, question=question),
            },
        ]




    # Query the RAG system with a user question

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

        # 1. Check TTL cache
        if use_cache and cache_key in self.cache:
            console.print("[dim]Cache hit — returning cached answer.[/]")
            cached_answer: str = self.cache[cache_key]
            self.memory.put(ChatMessage(role="user", content=cleaned_question))
            self.memory.put(ChatMessage(role="assistant", content=cached_answer))
            console.print(Panel(Markdown(cached_answer), title="Answer (Cached)"))
            elapsed = time.perf_counter() - t0
            console.print(f"[dim]Response time: {elapsed:.2f}s[/]")
            return cached_answer

        # 2. Hybrid retrieval (80% semantic and 20% BM25 weights)
        retrieved_nodes: List[NodeWithScore] = self.hybrid_retriever.retrieve(cleaned_question)

        # 3. Optional passage reranking
        fusion_scores = {item.node_id: item.score for item in retrieved_nodes}
        final_nodes = _select_passages(retrieved_nodes, self.top_k)
        reranked = False
        if self.use_reranker and self.reranker is not None and retrieved_nodes:
            query_bundle = QueryBundle(query_str=cleaned_question)
            # Score every candidate before taking the best passage from each page.
            scorer = self.reranker
            if self.passages_per_page == 2:
                scorer = scorer.model_copy(update={"top_n": len(retrieved_nodes)})
            scored = scorer.postprocess_nodes(
                retrieved_nodes,
                query_bundle=query_bundle,
            )
            final_nodes = _select_passages(scored, self.top_n_rerank)
            reranked = True

        context_parts: List[str] = []
        source_rows: List[Dict[str, Any]] = []
        for idx, item in enumerate(final_nodes, start=1):
            text = item.node.get_content()
            chunk_text = text.strip()
            source, page = _source_page(item)
            source = source or "N/A"
            if page is None:
                page = "-"
            if chunk_text:
                context_parts.append(
                    f"[Chunk {idx}] [Source: {source}, Page: {page}]\n{chunk_text}"
                )
            if show_sources:
                source_rows.append(
                    {
                        "text": text,
                        "source": source,
                        "page": page,
                        "word_count": len(text.split()),
                        "fusion_score": fusion_scores.get(item.node_id),
                        "rerank_score": item.score if reranked else None,
                    }
                )
        context_text = "\n\n".join(context_parts) if context_parts else "No relevant context found."

        # 4. Show sources
        if show_sources:
            _print_sources(
                docs=source_rows,
                method="Hybrid + Reranker" if reranked else "Hybrid",
            )


        # 5. Call Groq LLM with system prompt + memory + retrieved context
        messages = self._build_messages(cleaned_question, context_text, history)
        response = self.client.chat.completions.create(
            model=self.llm_model,
            messages=messages,  # type: ignore[arg-type]
            max_tokens=self.max_tokens,
        )

        answer = (response.choices[0].message.content or "").strip()

        # 6. Update chat memory and cache
        self.memory.put(ChatMessage(role="user", content=cleaned_question))
        self.memory.put(ChatMessage(role="assistant", content=answer))
        if use_cache:
            self.cache[cache_key] = answer

        # 7. Show the final answer
        console.print(Panel(Markdown(answer), title="Answer"))
        elapsed = time.perf_counter() - t0
        console.print(f"[dim]Response time: {elapsed:.2f}s[/]")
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
        model: Optional[str] = None, ) -> None:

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
