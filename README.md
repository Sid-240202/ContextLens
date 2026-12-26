# ContextLens

Ask questions about a PDF, check the cited pages, and compare retrieval results with and without reranking. ContextLens combines BM25 keyword search with semantic search, then uses Groq to answer from the retrieved passages. The evaluation dashboard shows which pages each method found and whether the answer is supported by the evidence.

## Retrieval results

On six questions about the NIST AI Risk Management Framework 1.0, the default pipeline ranked an expected page first for **5 of 6 questions** and in the top three for **6 of 6**. Reranking achieved **91.67% MRR@3** and **87.40% nDCG@3**. These six questions also guided configuration selection, so the scores describe this regression set.

| Method | k | Hit@k | Top-1 accuracy | Recall@k | MRR@k | nDCG@k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hybrid | 5 | 1.000 | 0.500 | 0.917 | 0.644 | 0.667 |
| Hybrid | 3 | 0.833 | 0.500 | 0.750 | 0.611 | 0.602 |
| Hybrid + BGE cross-encoder | 3 | 1.000 | 0.667 | 0.917 | 0.833 | 0.836 |
| Hybrid + ColBERTv2 (default) | 3 | 1.000 | 0.833 | 0.917 | 0.917 | 0.874 |

### Reranker comparison

PyLate and the earlier custom ColBERTv2 implementation returned the same three pages in the same order for every question. PyLate is the default because it handles token encoding and scoring through its built-in API. The BGE cross-encoder remains available for comparison.

| Reranker | MRR@3 | nDCG@3 | Top-1 accuracy | Median warm query | Passage preparation |
| --- | ---: | ---: | ---: | ---: | ---: |
| BGE cross-encoder | 83.33% | 83.63% | 66.67% | 528.68 ms | None |
| Custom ColBERTv2 (historical) | 91.67% | 87.40% | 83.33% | 22.08 ms | 3.56 s |
| **PyLate ColBERTv2** | **91.67%** | **87.40%** | **83.33%** | **21.46 ms** | **4.35 s** |

Each median covers six local queries with the answer cache disabled and a stub in place of Groq. Model loading and passage preparation happen before timing. An earlier 24-query comparison measured 503.8 ms for BGE and 19.86 ms for custom ColBERTv2. Timings vary across runs and machines. The small gap between the two ColBERT implementations falls within that variation.

### Choosing the candidate limit

The pipeline and evaluator share a default of `top_k=10`. In the earlier 70% semantic and 30% BM25 comparison below, 10 tied 15 for the best ranking scores and took less time in these local runs. Each run used `BAAI/bge-small-en-v1.5` embeddings, `BAAI/bge-reranker-base` reranking and a local stub for answer generation. Timings are machine-specific medians across the six reranked queries.

| Candidate limit | MRR@3 | nDCG@3 | Median query time |
| ---: | ---: | ---: | ---: |
| 5 | 66.67% | 60.22% | 134 ms |
| 10 | 83.33% | 83.63% | 242 ms |
| 15 | 83.33% | 83.63% | 375 ms |
| 20 | 75.00% | 77.48% | 527 ms |

## How it works

1. **Ingest.** LlamaIndex reads PDFs, splits pages into hierarchical chunks, and saves an embedded vector index and the chunks for reuse.
2. **Retrieve.** The pipeline combines BGE semantic search (80%) with BM25 keyword search (20%). It selects up to 10 candidate pages and keeps up to two passages per page.
3. **Rerank.** PyLate encodes passage tokens once when the index loads and keeps the vectors in memory. At query time, ColBERTv2 encodes the question separately. This approach is called late interaction. For each query token, MaxSim finds the strongest match among a passage’s tokens and sums those matches into a passage score.
4. **Answer.** Groq receives the best passage from each of the three highest-ranked pages, page labels and recent conversation. The prompt asks for citations and directs the model to abstain when the evidence is insufficient.

[![ContextLens architecture showing indexing, hybrid retrieval, ColBERTv2 reranking and evaluation](RAG/system_architecture.png)](RAG/system_architecture.svg)

The local app uses **FastAPI** for the API and **Gradio** for Chat and Evaluation. Web chats keep their histories separate. Direct pipeline queries can use a TTL cache keyed by both the question and conversation history. Web chat bypasses that cache.

## Quick start

Tested with Python 3.12. Clone the project and install the dependencies.

```bash
git clone https://github.com/Sid-240202/ContextLens.git
cd ContextLens
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Set `GROQ_API_KEY` in your local `.env` for chat and live evaluation. Download and index the official [NIST AI Risk Management Framework 1.0](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf) for the demo.

```bash
curl -fL https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf -o AI_Risk_Management.pdf
python -c 'from RAG.pipeline import RAGPipeline; RAGPipeline(use_reranker=False).ingest(["AI_Risk_Management.pdf"])'
python main.py
```

Run the indexing command above once for older indexes that lack `index_config.json`. When you supply source files, `ingest()` automatically rebuilds if the embedding model, chunk sizes, or overlap changed. Use `force=True` when the documents themselves change. The API and evaluator load an existing index without source files, so they require matching settings. For a custom embedding model, pass the same model name to `python -m RAG.eval --embedding-model MODEL`.

Open [the local app](http://127.0.0.1:7860) and ask **“What are the four functions of the AI Risk Management Framework?”** The first run may download model weights. The API docs are at [`/docs`](http://127.0.0.1:7860/docs).

## Try an evaluation question

In [`RAG/prompts.py`](RAG/prompts.py), replace the active `user_questions` assignment with one of the saved questions.

```python
user_questions = GOVERN_5_1_QUESTION
```

Run `python main.py --cli` and check the answer against page 24 of the NIST PDF. To see how the model handles a question outside the document, try `user_questions = ABSTENTION_QUESTIONS[0]`. To ask the active question about another PDF, run `python main.py path/to/document.pdf`.

The active question also drives the cache test. The full evaluation still runs its own cases. If you change what a retrieval question asks, update its expected pages and reference answer in [`RAG/eval.py`](RAG/eval.py). Keep the judge prompts fixed when comparing retrieval settings.

## Evaluation

After indexing the sample PDF, open the **Evaluation** tab or save a local report with `python -m RAG.eval > eval.json`. Compare `retrieval.summary` with the [results above](#retrieval-results) and inspect `retrieval.cases` for the expected and retrieved pages.

Run both supported rerankers against the same index. Compare `retrieval.summary.rerank_at_3`, the median of `reranked_query_ms` across cases and the separate `passage_preparation_ms` field.

```bash
python -m RAG.eval > rag_index/pylate.json
python -m RAG.eval --reranker-model BAAI/bge-reranker-base > rag_index/bge.json
```

Run `python -m RAG.eval --top-k 15` to change the candidate limit without rebuilding the index. Use `--passages-per-page 1` to compare with a single passage per page. Use `--leaf-size 256` (default) or `--leaf-size 512` to match the hierarchical index selected with `--index-dir`.

Run the regression tests with `python -m unittest discover -s tests`.

| Layer | Measurements |
| --- | --- |
| Retrieval | Page-level hit rate, recall, MRR, and NDCG. Compares hybrid retrieval with and without reranking for exact-term and paraphrase questions. |
| Grounding | Ragas Faithfulness, citation accuracy, abstention, and use of follow-up context. |
| System | p50 and p95 latency for cache hits and misses, cache isolation across histories, and literal braces in retrieved text. |

The default evaluation uses local retrieval and a stubbed completion, so its latency excludes Groq. Enable **Live Groq grounding checks** or run `python -m RAG.eval --live` to measure generation and score each retrieval arm with Ragas Context Precision and Context Recall against reference answers. That mode sends questions, retrieved excerpts, and follow-up context to Groq. The labeled retrieval set covers six questions about the NIST sample and is intended as a regression check.

## Project layout

| Path | Responsibility |
| --- | --- |
| [`main.py`](main.py) | Starts the web app or runs the saved CLI question |
| [`RAG/pipeline.py`](RAG/pipeline.py) | Ingestion, retrieval, reranking, and answer generation |
| [`RAG/prompts.py`](RAG/prompts.py) | Chat templates, CLI question, evaluation inputs, and judge prompts |
| [`RAG/eval.py`](RAG/eval.py) | Evaluation cases, scoring, and JSON reports |
| [`server/`](server/) | FastAPI endpoints and Gradio UI |

The repository excludes credentials, source PDFs, virtual environments, and generated indexes. Build indexes locally and load only saved indexes you trust.
