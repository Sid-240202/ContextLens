# ContextLens

Ask questions about a PDF, check the cited pages, and compare retrieval results with and without reranking. ContextLens combines BM25 keyword search with semantic search, then uses Groq to answer from the retrieved passages. The evaluation dashboard shows which pages each method found and whether the answer is supported by the evidence.

## How it works

1. **Ingest.** LlamaIndex reads PDFs, splits pages into hierarchical chunks, and saves an embedded vector index and the chunks for reuse.
2. **Retrieve.** Relative-score fusion combines vector and BM25 rankings. An optional cross-encoder reranks the top results.
3. **Answer.** Groq receives the selected chunks, page labels, and recent conversation. The system prompt asks for evidence-based answers and explicit abstention when the retrieved context is insufficient.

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

Open [the local app](http://127.0.0.1:7860) and ask **“What are the four functions of the AI Risk Management Framework?”** The first run may download model weights. The API docs are at [`/docs`](http://127.0.0.1:7860/docs).

## Try an evaluation question

In [`RAG/prompts.py`](RAG/prompts.py), replace the active `user_questions` assignment with one of the saved questions.

```python
user_questions = GOVERN_5_1_QUESTION
```

Run `python main.py --cli` and check the answer against page 24 of the NIST PDF. To see how the model handles a question outside the document, try `user_questions = ABSTENTION_QUESTIONS[0]`. To ask the active question about another PDF, run `python main.py path/to/document.pdf`.

The active question also drives the cache test. The full evaluation still runs its own cases. If you change what a retrieval question asks, update its expected pages and reference answer in [`RAG/eval.py`](RAG/eval.py). Keep the judge prompts fixed when comparing retrieval settings.

## Evaluation

Open the **Evaluation** tab or run `python -m RAG.eval` for a JSON report.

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
