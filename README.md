# ContextLens

Ask questions about a PDF, check the cited pages, and compare retrieval results with and without reranking. ContextLens combines BM25 keyword search with semantic search, then uses Gemini to answer from the retrieved passages. The evaluation dashboard shows which pages each method found and whether the answer is supported by the evidence.

## Retrieval results

On [150 questions](RAG/evaluation_questions.json) about the NIST AI Risk Management Framework, reranking increased first-place matches from **68 to 92** and top-three matches from **98 to 119**. This offline benchmark measures page retrieval on one PDF. It uses a local answer stub and does not measure answer quality or Gemini token usage.

| Method | Questions | Hit@3 | Top-1 accuracy | Recall@3 | MRR@3 | nDCG@3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hybrid | 150 | 65.33% | 45.33% | 63.00% | 54.00% | 55.52% |
| Hybrid + ColBERTv2 | 150 | 79.33% | 61.33% | 76.33% | 69.33% | 69.89% |
| Hybrid + ColBERTv2, additional questions only | 144 | 78.47% | 61.11% | 75.69% | 68.87% | 69.37% |

The current index uses 512, 256 and 128-token chunks with 40 tokens of overlap. The previous 256-token leaves and 75-token overlap achieved 67.00% MRR@3 and 67.76% nDCG@3 across the same 150 questions. Both runs used 80% semantic search, 20% BM25, ten candidate pages and up to two passages per page.

Of the 31 top-three misses, 23 had no expected page among the candidates. The remaining eight had a matching candidate outside the final three. Median local query times were 8.85 ms for hybrid search and 21.91 ms with reranking, excluding model startup and 5.76 seconds of passage preparation.

### Quick regression check

For the original six questions, the current configuration placed a labelled page first for four questions and in the top three for all six. MRR@3 fell from 91.67% to 80.56% and nDCG@3 from 87.40% to 82.29%. These six questions helped select the earlier configuration.

### Reranker comparison on the original six questions

With the earlier 256-token leaves, PyLate and the custom ColBERTv2 implementation returned the same three pages in the same order for every question. PyLate is the default because it handles token encoding and scoring through its built-in API. The BGE cross-encoder remains available for comparison.

| Reranker | MRR@3 | nDCG@3 | Top-1 accuracy | Median warm query | Passage preparation |
| --- | ---: | ---: | ---: | ---: | ---: |
| BGE cross-encoder | 83.33% | 83.63% | 66.67% | 528.68 ms | None |
| Custom ColBERTv2 (historical) | 91.67% | 87.40% | 83.33% | 22.08 ms | 3.56 s |
| **PyLate ColBERTv2** | **91.67%** | **87.40%** | **83.33%** | **21.46 ms** | **4.35 s** |

Each median covers six local queries with the answer cache disabled and a local answer stub. Model loading and passage preparation happen before timing. An earlier 24-query comparison measured 503.8 ms for BGE and 19.86 ms for custom ColBERTv2. Timings vary across runs and machines. The small gap between the two ColBERT implementations falls within that variation.

### Choosing the candidate limit

The pipeline and evaluator default to `top_k=10`, which achieved the highest MRR@3 and nDCG@3 on these six NIST questions. This historical sweep used 256-token leaves, 80% semantic search, 20% BM25 and PyLate ColBERTv2 with up to two passages per page. Median warm query times varied by less than half a millisecond across settings.

| Candidate limit | MRR@3 | nDCG@3 | Median warm query time |
| ---: | ---: | ---: | ---: |
| 5 | 66.67% | 60.22% | 21.45 ms |
| **10** | **91.67%** | **87.40%** | 21.21 ms |
| 15 | 83.33% | 83.63% | 21.64 ms |
| 20 | 83.33% | 83.63% | 21.34 ms |

## Engineering decisions and trade-offs

### Why switch from a cross-encoder to ColBERT?

The BGE cross-encoder processes the question together with every candidate passage on every query. ColBERT lets us prepare passage vectors once, then encode only the new question and compare token vectors. On the [historical six-question benchmark](#reranker-comparison-on-the-original-six-questions), median warm query time fell from **528.68 ms to 21.46 ms** (95.94% lower, about 24.6× faster). Both models achieved **100% Hit@3 and 91.67% Recall@3**. ColBERT also ranked relevant pages higher, improving MRR@3 from 83.33% to 91.67% and nDCG@3 from 83.63% to 87.40%.

The trade-off is **4.35 seconds of passage preparation** in that run and extra memory for token vectors. A short-lived process may spend more time preparing passages than it saves on queries. The speedup measures local retrieval and reranking with a stubbed answer. It excludes Gemini generation and has not been established for the full 150-question set.

### Where retrieval still loses relevant pages

| Decision | Benefit | Cost or limitation |
| --- | --- | --- |
| 80% semantic search and 20% BM25 | Matches paraphrases while retaining exact terms such as NIST identifiers | Requires two retrieval methods and a fusion weight that may need tuning on another corpus |
| Ten candidate pages | Bounds reranking work and performed best in the earlier sweep | ColBERT can only reorder candidates. In 23 of 31 full-benchmark misses, no labelled page reached it |
| Up to two passages per page, then one per cited source page in the prompt | Keeps repeated chunks from crowding out other pages | A second supporting passage on the same page can be lost |
| 128-token leaves with 40-token overlap | Smaller evidence excerpts and better ranking on the full benchmark | More passages to index and less surrounding context. Scores fell on the original six questions |
| Automatic rebuild when indexing settings change | Prevents reuse of incompatible vectors | Slower startup after a change and requires access to all original files |

For the 23 candidate misses, a useful next experiment is to increase candidate coverage and measure the extra latency. The other eight misses had a labelled candidate, so changes to ranking or passage selection could help. Hybrid@3 and Reranked@3 isolate the effect of reranking at the same cutoff. Hybrid@5 reuses the same local results and adds no Gemini calls.

### How evaluation protects Gemini quota

Generating an answer is only part of the cost. Comprehensive Ragas checks can send the same evidence to Gemini repeatedly for different judgments. A fresh six-question run with reranking can require about **135 requests** to finish. For routine checks, [Live answers](#choose-an-evaluation-mode) combines three judgments into one call per answer, bringing the same six questions to **12 requests** before retries. This skips deeper checks such as claim-level faithfulness. Offline retrieval makes **zero requests** and cannot assess generated answers.

The evaluator defaults to **12 new requests per run and five per minute**, including retries. It saves completed responses locally so an interrupted run can resume without paying for identical requests again. Pacing takes longer, and cached answers may contain private source text. [Quota controls and retry behaviour](#control-gemini-usage-and-resume-a-run) explain how to resume safely.

**Requests and tokens are different budgets.** Shorter passages can reduce input size, but conversation history, prompts, evidence and generated text all affect usage. The evaluator reports provider-supplied token counts. The request limits apply per evaluation process and cannot prevent exhaustion of a shared token quota.

## How it works

1. **Ingest.** LlamaIndex reads PDFs, splits pages into hierarchical chunks, and saves an embedded vector index and the chunks for reuse.
2. **Retrieve.** The pipeline combines BGE semantic search (80%) with BM25 keyword search (20%). It selects up to 10 candidate pages and keeps up to two passages per page.
3. **Rerank.** PyLate encodes passage tokens once when the index loads and keeps the vectors in memory. At query time, ColBERTv2 encodes the question separately. This approach is called late interaction. For each query token, MaxSim finds the strongest match among a passage’s tokens and sums those matches into a passage score.
4. **Answer.** Gemini receives the best passage from each of up to five highest-ranked pages, page labels and recent conversation. The prompt asks for citations and directs the model to abstain when the evidence is insufficient.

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

Set `GEMINI_API_KEY` in your local `.env` for chat and live evaluation. The alternate spelling `GEMENI_API_KEY` also works. If both are present, the standard spelling takes priority. Chat and the Ragas judge default to `gemini-3.1-flash-lite` through [Google's OpenAI-compatible endpoint](https://ai.google.dev/gemini-api/docs/openai). Only a Google key is required. Restart the app after changing keys. Download and index the official [NIST AI Risk Management Framework 1.0](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf) for the demo.

```bash
curl -fL https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf -o AI_Risk_Management.pdf
python -c 'from RAG.pipeline import RAGPipeline; RAGPipeline(use_reranker=False).ingest(["AI_Risk_Management.pdf"])'
python main.py
```

Edit [`RAG/config.py`](RAG/config.py) to change shared defaults. Restart the app after a change. When the chunk sizes, overlap or embedding model change, the app and evaluator automatically rebuild an incompatible saved index using the recorded input paths. Older indexes use file metadata from the document store. All original files must be available to rebuild. If any are missing, restore them or supply the complete set explicitly with `ingest(paths, force=True)`. Use that same call when the file contents change. Only load indexes from trusted sources.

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

Run `python -m RAG.eval --top-k 15` to change the candidate limit without rebuilding the index. Use `--passages-per-page 1` to compare with a single passage per page. The evaluator defaults to 128-token leaves and 40-token overlap. The evaluator rejects incompatible overrides on the main chat index. To compare against the earlier settings, build a separate index once and evaluate it with the same settings.

```bash
python -c 'from RAG.pipeline import RAGPipeline; RAGPipeline(use_reranker=False, chunk_sizes=(1024, 512, 256), chunk_overlap=75).ingest(["AI_Risk_Management.pdf"], index_dir="rag_index/experiments/previous")'
python -m RAG.eval --index-dir rag_index/experiments/previous --leaf-size 256 --chunk-overlap 75
```

| Layer | Measurements |
| --- | --- |
| Retrieval | Page-level hit rate, recall, MRR, and NDCG. Compares hybrid retrieval with and without reranking for exact-term and paraphrase questions. |
| Grounding | Ragas Faithfulness, citation accuracy, abstention, and use of follow-up context. |
| System | p50 and p95 latency for cache hits and misses, cache isolation across histories, and literal braces in retrieved text. |

Chat and live answer generation use up to five reranked pages. The ranking benchmark still scores the first three for comparison with earlier results.

### Choose an evaluation mode

Offline retrieval is the default. It measures ranking, query time and cache behaviour using a local answer stub. The two live modes send questions and retrieved evidence to Gemini, and may also send reference answers, generated replies and follow-up history.

| Mode | Quick command | Gemini requests for six questions before reuse or retries |
| --- | --- | ---: |
| Offline retrieval | `python -m RAG.eval` | 0 |
| Live answers | `python -m RAG.eval --live` | 12 |
| Comprehensive Ragas | `python -m RAG.eval --comprehensive` | About 135 with reranking |

**Live answers** generates one answer and one combined assessment per question. The judge scores relevance, faithfulness and citation accuracy from 0 to 1. These are model estimates with a different scoring procedure from Ragas. Choose **Comprehensive Ragas** for context precision, context recall, claim-level faithfulness, citation checks, abstention and follow-up tests. The previous `--live` behaviour moved to `--comprehensive`.

### Control Gemini usage and resume a run

Both live modes share **20,000 input and output tokens per run** across answers and judging, with **12 new requests per run** and **5 requests per minute** including retries. Change these defaults in the dashboard or CLI. Cached responses spend neither tokens nor requests.

Before each new call, the evaluator estimates prompt tokens from the JSON request size (one token per three UTF-8 bytes) and reserves the requested output allowance, using 1,024 when unspecified. It pauses if the estimate exceeds the remaining budget. After a response, it counts Gemini's reported total instead of the estimate. Missing usage data pauses further uncached calls. The dashboard and JSON `usage` show the budget and reported usage.

This is a per-run estimate. Actual usage can exceed the budget on the last call. Chat and other processes have separate usage and may draw from the same provider quota.

```bash
python -m RAG.eval --live --max-requests 4 --rpm 5 --token-budget 8000
python -m RAG.eval --comprehensive --max-requests 12 --rpm 5
```

The dashboard supports both live modes on Quick. Use the CLI for live runs on all 150 questions by adding `--benchmark full`. The budget stays the same. A fresh comprehensive run will normally pause before completion.

### Replay or refresh live evaluations

Leave **Use cached responses** checked to reuse completed calls and save new ones. Uncheck it or pass `--no-cache` to run fresh Live Answers or Comprehensive Ragas checks. Fresh runs leave existing entries untouched, spend quota on every new call and cannot resume from checkpoints. Offline retrieval is unaffected.

The dashboard and JSON report show the cache hit ratio (hits divided by all lookups, excluding retries) and estimated tokens saved. The estimate sums historical token counts for reused responses. Responses without complete counts are excluded and counted separately. A fresh call could use a different number of tokens.

To remove saved answers and judgments, open **Manage evaluation cache**, tick the confirmation box and click **Clear evaluation cache**. This removes only cached Gemini responses in the default index. It preserves the PDF, vectors and reports. The equivalent API call is `DELETE /evaluations/cache?confirm=true`. Avoid clearing while a separate CLI evaluation is running.

With caching enabled:

- Each completed response is saved under `.evaluation_cache/` in the index directory. Identical model requests reuse the response across rankings and restarts. Changed questions, prompts, models or evidence produce different keys.
- When paused, the CLI prints the report and exits with code 3. The dashboard shows the reason and retains offline results. Run the same command again to resume with fresh request and token allowances. If a single request exceeds the entire allowance, increase the token budget to the estimate shown. The dashboard also pauses before starting a call too close to its five-minute timeout.
- On HTTP 429 the evaluator retries once when Gemini supplies a numeric Retry-After of at most 60 seconds and budget permits. Otherwise wait for quota to reset before resuming.
- Treat the local cache as private. It can contain answers and quoted source text. Remove that cache directory to force fresh judgments. Chat does not use this evaluation cache.

The `/evaluations` API accepts `mode` (`offline`, `live`, `comprehensive`), `max_requests` (1–150), `rpm` (1–60), `token_budget` (positive integer) and `use_cache` (default true). Existing clients using `live: true` get lightweight scoring when `mode` is omitted.

## Tests

All **70 tests** passed locally on Python 3.12 with the NIST PDF present.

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
| [`RAG/config.py`](RAG/config.py) | Shared model, chunking, search and evaluation defaults |
| [`RAG/pipeline.py`](RAG/pipeline.py) | `RAGPipeline` coordinates ingestion and queries, manages the cache and keeps chat history |
| [`RAG/ingestion.py`](RAG/ingestion.py) | `DocumentIngestor` loads documents, splits passages and builds or restores the vector index |
| [`RAG/retrieval.py`](RAG/retrieval.py) | `HybridRetriever` combines vector and BM25 results and limits passages per page |
| [`RAG/reranker.py`](RAG/reranker.py) | `ColBERTRerank` caches passage vectors and ranks candidates using PyLate. A cross-encoder is available for comparison |
| [`RAG/generation.py`](RAG/generation.py) | `AnswerGenerator` formats citations, assembles the prompt and requests an answer |
| [`RAG/completion.py`](RAG/completion.py) | Shared interface for Gemini and the local evaluation recorder |
| [`RAG/prompts.py`](RAG/prompts.py) | Chat templates, CLI question, evaluation inputs, and judge prompts |
| [`RAG/eval.py`](RAG/eval.py) | Benchmark selection, scoring, and JSON reports |
| [`RAG/evaluation_budget.py`](RAG/evaluation_budget.py) | Gemini request pacing, response checkpoints and usage accounting |
| [`RAG/evaluation_questions.json`](RAG/evaluation_questions.json) | 150 NIST questions with references and page labels |
| [`testings/`](testings/) | Pipeline, evaluation, CLI, API, and dashboard tests |
| [`server/`](server/) | FastAPI endpoints and Gradio UI |

The repository excludes credentials, source PDFs, virtual environments, and generated indexes. Build indexes locally and load only saved indexes you trust.
