# ContextLens

ContextLens is a PDF question-answering app that combines BM25 keyword search and semantic vector search with Groq answers that cite the source PDF and page. The same app includes an evaluation dashboard for testing when reranking helps and how the system behaves with and without a cache hit.

## How it works

1. **Ingest.** LlamaIndex reads PDFs, splits pages into hierarchical chunks, and saves an embedded vector index and the chunks for reuse.
2. **Retrieve.** Relative-score fusion combines vector and BM25 rankings. An optional cross-encoder reranks the top results.
3. **Answer.** Groq receives the selected chunks, page labels, and recent conversation. The system prompt asks for evidence-based answers and explicit abstention when the retrieved context is insufficient.

The local app uses **FastAPI** for the API and **Gradio** for Chat and Evaluation. Web chats keep their histories separate. Direct pipeline queries can use a TTL cache keyed by both the question and conversation history. Web chat bypasses that cache.

## Quick start

Tested with Python 3.12. From the repository root, create the environment and install the dependencies.

```bash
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

For a terminal run, edit `user_questions` in [`RAG/prompts.py`](RAG/prompts.py) and use `python main.py --cli`. You can also run a question against a different file with `python main.py path/to/document.pdf`.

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
| [`RAG/prompts.py`](RAG/prompts.py) | Prompt templates and the active CLI question |
| [`RAG/eval.py`](RAG/eval.py) | Evaluation cases, scoring, and JSON reports |
| [`server/`](server/) | FastAPI endpoints and Gradio UI |

The repository excludes credentials, source PDFs, virtual environments, and generated indexes. Build indexes locally and load only saved indexes you trust.
