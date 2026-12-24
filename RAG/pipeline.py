from __future__ import annotations

import json
import os
import pickle
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, cast

from cachetools import TTLCache
from groq import Groq
from llama_index.core import (
    SimpleDirectoryReader,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
from llama_index.core.llms import ChatMessage, MockLLM
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.node_parser import (
    HierarchicalNodeParser,
    get_leaf_nodes,
)
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.retrievers.fusion_retriever import FUSION_MODES
from llama_index.core.schema import NodeWithScore, QueryBundle
from llama_index.core.storage.chat_store import SimpleChatStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.postprocessor.sbert_rerank import SentenceTransformerRerank
from llama_index.retrievers.bm25 import BM25Retriever
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from dotenv import load_dotenv

if __package__:
    from . import prompts
    from .completion import CompletionClient
else:
    import prompts
    from completion import CompletionClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INDEX_DIR = PROJECT_ROOT / "rag_index"
DEFAULT_EMBEDDING = "BAAI/bge-small-en-v1.5"

load_dotenv(PROJECT_ROOT / ".env")
console = Console()


def _source_page(item: NodeWithScore) -> tuple[Any, Any]:
    metadata = item.node.metadata
    source = metadata.get("file_name") or metadata.get("source") or metadata.get("file_path")
    page = metadata.get("page_label")
    return source, metadata.get("page") if page is None else page


class _PageFusionRetriever(QueryFusionRetriever):
    def _relative_score_fusion(self, results, dist_based=False) -> List[NodeWithScore]:
        # LlamaIndex applies top_k after fusion. Keep the best chunk per page first.
        ranked = super()._relative_score_fusion(results, dist_based=dist_based)
        seen = set()
        unique = []
        for item in ranked:
            source, page = _source_page(item)
            if source and page is not None and str(page).strip():
                key = (str(source), str(page).strip())
                if key in seen:
                    continue
                seen.add(key)
            unique.append(item)
        return unique


class RAGPipeline:
    def __init__(
        self,
        system_prompt: Optional[str] = None,
        use_reranker: bool = True,
        show_reranker_comparison: bool = True,
        cache_ttl: int = 3600,
        embedding_model: str = DEFAULT_EMBEDDING,
        reranker_model: str = "BAAI/bge-reranker-base",
        top_k: int = 20,
        top_n_rerank: int = 5,
        max_tokens: int = 1024,
        llm_model: str = "openai/gpt-oss-120b",
        chunk_sizes: tuple[int, ...] = (1024, 512, 256),
        chunk_overlap: int = 75,
    ):
        self.system_prompt = prompts.system_prompt if system_prompt is None else system_prompt
        self.llm_model = llm_model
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
        self.vector_index: Optional[VectorStoreIndex] = None
        self.bm25_retriever: Optional[BM25Retriever] = None
        self.hybrid_retriever: Optional[QueryFusionRetriever] = None

        self.reranker: Optional[SentenceTransformerRerank] = (
            SentenceTransformerRerank(model=reranker_model, top_n=top_n_rerank)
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

    def _build_hybrid_retriever(self) -> Optional[QueryFusionRetriever]:
        if self.vector_index is None or self.bm25_retriever is None:
            return None
        vector_retriever = self.vector_index.as_retriever(similarity_top_k=self.top_k)
        return _PageFusionRetriever(
            retrievers=[vector_retriever, self.bm25_retriever],
            llm=MockLLM(),
            retriever_weights=[0.5, 0.5],
            similarity_top_k=self.top_k,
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
        all_nodes = node_parser.get_nodes_from_documents(docs)
        self.nodes = get_leaf_nodes(all_nodes)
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

        # 2. Hybrid retrieval (equal semantic and BM25 weights, one chunk per known page)
        retrieved_nodes: List[NodeWithScore] = self.hybrid_retriever.retrieve(cleaned_question)

        # 3. Optional cross-encoder reranking
        fusion_scores = {item.node_id: item.score for item in retrieved_nodes}
        final_nodes: List[NodeWithScore] = retrieved_nodes
        reranked = False
        if self.use_reranker and self.reranker is not None and retrieved_nodes:
            query_bundle = QueryBundle(query_str=cleaned_question)
            final_nodes = self.reranker.postprocess_nodes(
                retrieved_nodes,
                query_bundle=query_bundle,
            )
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
        if model is None:
            model = self._reranker_model_name
        if self.reranker is None or self._reranker_model_name != model:
            self.reranker = SentenceTransformerRerank(
                model=model,
                top_n=self.top_n_rerank,
            )
            self._reranker_model_name = model
        self.use_reranker = True
        console.print("[green]Reranker ENABLED[/]")

    def disable_reranker(self) -> None:
        self.use_reranker = False
        console.print("[yellow]Reranker DISABLED[/]")

    def compare_reranker(
        self,
        question: str,
        model: Optional[str] = None, ) -> None:

        previous_setting = self.use_reranker
        previous_reranker = self.reranker
        previous_model = self._reranker_model_name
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



def _print_sources(docs: List[Dict[str, Any]], method: str) -> None:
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
