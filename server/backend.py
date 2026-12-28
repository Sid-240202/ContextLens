"""FastAPI service for the saved RAG index."""

from contextlib import asynccontextmanager
import json
from pathlib import Path
import subprocess
import sys
from threading import Lock
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from groq import APIError, AuthenticationError
from pydantic import BaseModel, Field

MAX_HISTORY_MESSAGES = 20
EVALUATION_TIMEOUT = 300
PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=8000)
    history: list[Turn] = Field(default_factory=list, max_length=MAX_HISTORY_MESSAGES)


class ChatResponse(BaseModel):
    answer: str


class EvaluationRequest(BaseModel):
    reranker: bool = True
    live: bool = False
    benchmark: Literal["quick", "full"] = "quick"


def load_pipeline():
    if "." in __package__:
        from ..RAG.pipeline import DEFAULT_INDEX_DIR, RAGPipeline
    else:
        from RAG.pipeline import DEFAULT_INDEX_DIR, RAGPipeline

    if not all((DEFAULT_INDEX_DIR / name).is_file() for name in ("docstore.json", "nodes.pkl")):
        raise RuntimeError("The saved rag_index is missing. Ingest a document before starting the API.")
    pipeline = RAGPipeline()
    pipeline.ingest([])
    return pipeline


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.pipeline = load_pipeline()
    app.state.query_lock = Lock()
    app.state.evaluation_lock = Lock()
    yield
    app.state.pipeline.client.close()


app = FastAPI(title="RAG API", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(body: ChatRequest, request: Request):
    from llama_index.core.llms import ChatMessage

    question = body.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question must not be empty.")

    pipeline = request.app.state.pipeline
    with request.app.state.query_lock:
        pipeline.memory.reset()
        try:
            for turn in body.history:
                pipeline.memory.put(ChatMessage(role=turn.role, content=turn.content))
            answer = pipeline.query(question, use_cache=False, show_sources=False)
        except AuthenticationError as exc:
            raise HTTPException(status_code=502, detail="Groq rejected the backend API key.") from exc
        except APIError as exc:
            raise HTTPException(status_code=502, detail="Groq could not complete the request.") from exc
        finally:
            pipeline.memory.reset()
    return ChatResponse(answer=answer)


@app.post("/evaluations")
def run_evaluation(body: EvaluationRequest, request: Request):
    # The evaluator instruments the pipeline, so run it outside the chat process.
    if body.live and body.benchmark == "full":
        raise HTTPException(status_code=422, detail="Use python -m RAG.eval --benchmark full --live for all 150 live checks.")
    command = [sys.executable, "-B", "-m", "RAG.eval", "--benchmark", body.benchmark]
    if not body.reranker:
        command.append("--skip-reranker")
    if body.live:
        command.append("--live")

    lock = request.app.state.evaluation_lock
    if not lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="An evaluation is already running.")
    try:
        completed = subprocess.run(
            command, cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=EVALUATION_TIMEOUT
        )
        if completed.returncode not in {0, 1} or not completed.stdout.strip():
            if "AuthenticationError" in completed.stderr:
                detail = "Groq rejected the API key during the live evaluation."
            else:
                detail = "Evaluation failed. Check the saved index and local model availability."
            raise HTTPException(status_code=502, detail=detail)
        try:
            return json.loads(completed.stdout)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=502, detail="The evaluator returned an invalid report.") from exc
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(status_code=504, detail="The evaluation timed out.") from exc
    finally:
        lock.release()
