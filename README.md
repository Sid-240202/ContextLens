# ContextLens

Ask questions about a PDF, check the cited pages, and compare retrieval results with and without reranking. ContextLens combines BM25 keyword search with semantic search, then uses Groq to answer from the retrieved passages. The evaluation dashboard shows which pages each method found and whether the answer is supported by the evidence.

## Retrieval results

On [150 questions](RAG/evaluation_questions.json) about the NIST AI Risk Management Framework 1.0, ColBERTv2 reranking increased first-place matches from **74 to 91** and top-three matches from **105 to 113**. MRR@3 rose from **0.580 to 0.670**. These results measure page retrieval on one PDF. The benchmark used a local substitute for Groq and did not score generated answers.

| Method | Questions | Hit@3 | Top-1 accuracy | Recall@3 | MRR@3 | nDCG@3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hybrid | 150 | 70.00% | 49.33% | 68.33% | 58.00% | 59.89% |
| Hybrid + ColBERTv2 | 150 | 75.33% | 60.67% | 73.33% | 67.00% | 67.76% |
| Hybrid + ColBERTv2, additional questions only | 144 | 74.31% | 59.72% | 72.57% | 65.97% | 66.94% |

The full run used 80% semantic search, 20% BM25, ten candidate pages and up to two passages per page. Median local query time was **8.16 ms** for hybrid search and **21.54 ms** with reranking. These timings exclude model loading and the one-time 3.56 seconds spent preparing passage vectors. Timings vary by machine.

Of the 37 top-three misses, 23 had no expected page among the candidates. In the remaining 14, reranking placed all expected pages outside the top three. A page can contain several passages, and the labels may omit alternative passages that also support a correct answer.

### Quick regression check

On six questions about the NIST AI Risk Management Framework 1.0, the default pipeline ranked an expected page first for **5 of 6 questions** and in the top three for **6 of 6**. Reranking achieved **91.67% MRR@3** and **87.40% nDCG@3**. These six questions also guided configuration selection, so the scores describe this regression set.

| Method | k | Hit@k | Top-1 accuracy | Recall@k | MRR@k | nDCG@k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hybrid | 5 | 1.000 | 0.500 | 0.917 | 0.644 | 0.667 |
| Hybrid | 3 | 0.833 | 0.500 | 0.750 | 0.611 | 0.602 |
| Hybrid + BGE cross-encoder | 3 | 1.000 | 0.667 | 0.917 | 0.833 | 0.836 |
| Hybrid + ColBERTv2 (default) | 3 | 1.000 | 0.833 | 0.917 | 0.917 | 0.874 |

### Reranker comparison on the original six questions

PyLate and the earlier custom ColBERTv2 implementation returned the same three pages in the same order for every question. PyLate is the default because it handles token encoding and scoring through its built-in API. The BGE cross-encoder remains available for comparison.

| Reranker | MRR@3 | nDCG@3 | Top-1 accuracy | Median warm query | Passage preparation |
| --- | ---: | ---: | ---: | ---: | ---: |
| BGE cross-encoder | 83.33% | 83.63% | 66.67% | 528.68 ms | None |
| Custom ColBERTv2 (historical) | 91.67% | 87.40% | 83.33% | 22.08 ms | 3.56 s |
| **PyLate ColBERTv2** | **91.67%** | **87.40%** | **83.33%** | **21.46 ms** | **4.35 s** |

Each median covers six local queries with the answer cache disabled and a stub in place of Groq. Model loading and passage preparation happen before timing. An earlier 24-query comparison measured 503.8 ms for BGE and 19.86 ms for custom ColBERTv2. Timings vary across runs and machines. The small gap between the two ColBERT implementations falls within that variation.

### Choosing the candidate limit

The pipeline and evaluator default to `top_k=10`, which achieved the highest MRR@3 and nDCG@3 on these six NIST questions. This separate sweep used 80% semantic search, 20% BM25 and PyLate ColBERTv2 with up to two passages per page. Median warm query times varied by less than half a millisecond across settings.

| Candidate limit | MRR@3 | nDCG@3 | Median warm query time |
| ---: | ---: | ---: | ---: |
| 5 | 66.67% | 60.22% | 21.45 ms |
| **10** | **91.67%** | **87.40%** | 21.21 ms |
| 15 | 83.33% | 83.63% | 21.64 ms |
| 20 | 83.33% | 83.63% | 21.34 ms |

## How it works

1. **Ingest.** LlamaIndex reads PDFs, splits pages into hierarchical chunks, and saves an embedded vector index and the chunks for reuse.
2. **Retrieve.** The pipeline combines BGE semantic search (80%) with BM25 keyword search (20%). It selects up to 10 candidate pages and keeps up to two passages per page.
3. **Rerank.** PyLate encodes passage tokens once when the index loads and keeps the vectors in memory. At query time, ColBERTv2 encodes the question separately. This approach is called late interaction. For each query token, MaxSim finds the strongest match among a passage’s tokens and sums those matches into a passage score.
4. **Answer.** Groq receives the best passage from each of the three highest-ranked pages, page labels and recent conversation. The prompt asks for citations and directs the model to abstain when the evidence is insufficient.

[![ContextLens architecture showing indexing, hybrid retrieval, ColBERTv2 reranking and evaluation](RAG/system_architecture.png)](RAG/system_architecture.png)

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

The active question also drives the cache test. Both benchmarks read their own cases from [`RAG/evaluation_questions.json`](RAG/evaluation_questions.json). Keep the first six in sync with the examples in `RAG/prompts.py`. Each case includes expected PDF page labels, a reference answer and a short evidence phrase for each page. Only the question goes into retrieval.

## Evaluation

After indexing the sample PDF, choose **Quick** (the default six) or **Full** (150) in the **Evaluation** tab. The full benchmark combines the original six with 144 additional questions. It covers nine topics with 75 exact-term questions and 75 paraphrases.

```bash
python -m RAG.eval > rag_index/benchmark-quick.json
python -m RAG.eval --benchmark full > rag_index/benchmark-full.json
python -m RAG.eval --benchmark full --skip-reranker > rag_index/benchmark-hybrid.json
```

Compare `retrieval.summary` with the [results above](#retrieval-results). Use `retrieval.breakdowns` to compare topics, question types and the original versus additional questions. The `retrieval.cases` list contains page rankings and timings. Each entry in `retrieval.misses` shows the expected and returned pages and whether any expected page was available before reranking (`candidate_hit`). The `retrieval.latency_ms` section gives p50 and p95 query times.

Run both supported rerankers against the same index. Compare `retrieval.summary.rerank_at_3`, the median of `reranked_query_ms` across cases and the separate `passage_preparation_ms` field.

```bash
python -m RAG.eval > rag_index/pylate.json
python -m RAG.eval --reranker-model BAAI/bge-reranker-base > rag_index/bge.json
```

Run `python -m RAG.eval --top-k 15` to change the candidate limit without rebuilding the index. Use `--passages-per-page 1` to compare with a single passage per page. Use `--leaf-size 256` (default) or `--leaf-size 512` to match the hierarchical index selected with `--index-dir`.

| Layer | Measurements |
| --- | --- |
| Retrieval | Page-level hit rate, recall, MRR, and NDCG. Compares hybrid retrieval with and without reranking for exact-term and paraphrase questions. |
| Grounding | Ragas Faithfulness, citation accuracy, abstention, and use of follow-up context. |
| System | p50 and p95 latency for cache hits and misses, cache isolation across histories, and literal braces in retrieved text. |

Both benchmarks use local retrieval and a stubbed completion by default, so query times exclude Groq. Enable **Live Groq grounding checks** for Quick or run `python -m RAG.eval --live` to measure generation and score each retrieval method with Ragas Context Precision and Context Recall. Live mode sends questions, retrieved excerpts, reference answers and follow-up context to Groq. A full live run can make many API calls and exceed the web app's five-minute timeout. It is available only through `python -m RAG.eval --benchmark full --live`.

## Tests

All **48 tests** passed locally on Python 3.12 with the NIST PDF present. Coverage across `RAG`, `server` and `main.py` reached **99.21% of statements** and **97.00% of branches**.

Run from the project root with the virtual environment active. The tests use local fixtures and mock external model calls. The evidence check reads `AI_Risk_Management.pdf` from the project root and skips if the PDF is absent.

```bash
python -m pip install -r requirements-dev.txt
python -m unittest discover -s testings -v
```

To measure statement and branch coverage, run the suite under Coverage.py.

```bash
python -m coverage run --branch --source=RAG,server,main -m unittest discover -s testings
python -m coverage report -m
```

## Project layout

Use `RAGPipeline` as the entry point for Python applications. After the [quick start](#quick-start), pass an empty list to `ingest()` to reuse the saved index. The pipeline prints the answer and its source pages.

```python
from RAG.pipeline import RAGPipeline

rag = RAGPipeline()
rag.ingest([])
answer = rag.query("What are the four functions of the AI Risk Management Framework?")
```

The refactor preserves the saved index format. All 150 benchmark questions returned the same candidate pages and final page rankings before and after the split.

| Path | Responsibility |
| --- | --- |
| [`main.py`](main.py) | Starts the web app or runs the saved CLI question |
| [`RAG/pipeline.py`](RAG/pipeline.py) | `RAGPipeline` coordinates ingestion and queries, manages the cache and keeps chat history |
| [`RAG/ingestion.py`](RAG/ingestion.py) | `DocumentIngestor` loads documents, splits passages and builds or restores the vector index |
| [`RAG/retrieval.py`](RAG/retrieval.py) | `HybridRetriever` combines vector and BM25 results and limits passages per page |
| [`RAG/reranker.py`](RAG/reranker.py) | `ColBERTRerank` caches passage vectors and ranks candidates using PyLate. A cross-encoder is available for comparison |
| [`RAG/generation.py`](RAG/generation.py) | `AnswerGenerator` formats citations, assembles the prompt and requests an answer |
| [`RAG/completion.py`](RAG/completion.py) | Shared interface for Groq and the local evaluation recorder |
| [`RAG/prompts.py`](RAG/prompts.py) | Chat templates, CLI question, evaluation inputs, and judge prompts |
| [`RAG/eval.py`](RAG/eval.py) | Benchmark selection, scoring, and JSON reports |
| [`RAG/evaluation_questions.json`](RAG/evaluation_questions.json) | 150 NIST questions with references and page labels |
| [`testings/`](testings/) | Pipeline, evaluation, CLI, API, and dashboard tests |
| [`server/`](server/) | FastAPI endpoints and Gradio UI |

The repository excludes credentials, source PDFs, virtual environments, and generated indexes. Build indexes locally and load only saved indexes you trust.
