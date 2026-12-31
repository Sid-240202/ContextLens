"""FastAPI service for the saved RAG index."""

from contextlib import asynccontextmanager
import json
from pathlib import Path
import re
import subprocess
import sys
from threading import Lock
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from openai import APIError, AuthenticationError, RateLimitError
from pydantic import BaseModel, Field

if __package__ and "." in __package__:
    from ..RAG.config import DEFAULT_INDEX_DIR, DEFAULT_TOKEN_BUDGET
else:
    from RAG.config import DEFAULT_INDEX_DIR, DEFAULT_TOKEN_BUDGET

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
    live: bool = False  # Older clients can still request lightweight evaluation.
    mode: Literal["offline", "live", "comprehensive"] | None = None
    max_requests: int = Field(default=12, ge=1, le=150)
    use_cache: bool = True
    token_budget: int = Field(default=DEFAULT_TOKEN_BUDGET, ge=1)
    rpm: int = Field(default=5, ge=1, le=60)
    benchmark: Literal["quick", "full"] = "quick"


def load_pipeline():
    if __package__ and "." in __package__:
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
        except RateLimitError as exc:
            raise HTTPException(status_code=429, detail="Gemini quota exceeded. Retry later.") from exc
        except AuthenticationError as exc:
            raise HTTPException(status_code=502, detail="Gemini rejected the backend API key.") from exc
        except APIError as exc:
            raise HTTPException(status_code=502, detail="Gemini could not complete the request.") from exc
        finally:
            pipeline.memory.reset()
    return ChatResponse(answer=answer)


@app.delete("/evaluations/cache")
def clear_evaluation_cache(request: Request, confirm: bool = False):
    """Delete only hashed Gemini response files for the default web index."""
    if not confirm:
        raise HTTPException(status_code=422, detail="Confirm cache deletion first.")
    lock = request.app.state.evaluation_lock
    if not lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Wait for the running evaluation to finish.")
    try:
        directory = DEFAULT_INDEX_DIR / ".evaluation_cache"
        if directory.is_symlink() or DEFAULT_INDEX_DIR.is_symlink():
            raise HTTPException(status_code=409, detail="Refusing to clear a linked cache folder.")
        deleted = 0
        for path in directory.glob("*.json"):
            if re.fullmatch(r"[0-9a-f]{64}\.json", path.name) and not path.is_symlink() and path.is_file():
                path.unlink()
                deleted += 1
        return {"deleted": deleted}
    except OSError as exc:
        raise HTTPException(status_code=500, detail="Could not clear all evaluation responses.") from exc
    finally:
        lock.release()


@app.post("/evaluations")
def run_evaluation(body: EvaluationRequest, request: Request):
    # The evaluator instruments the pipeline, so run it outside the chat process.
    mode = body.mode or ("live" if body.live else "offline")
    if mode != "offline" and body.benchmark == "full":
        raise HTTPException(status_code=422, detail="Use the CLI for live evaluations of all 150 questions.")
    command = [sys.executable, "-B", "-m", "RAG.eval", "--benchmark", body.benchmark]
    if not body.reranker:
        command.append("--skip-reranker")
    if mode != "offline":
        if not body.use_cache:
            command.append("--no-cache")
        command.extend(["--" + mode, "--max-requests", str(body.max_requests),
                        "--token-budget", str(body.token_budget), "--rpm", str(body.rpm), "--web-timeout", str(EVALUATION_TIMEOUT)])

    lock = request.app.state.evaluation_lock
    if not lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="An evaluation is already running.")
    try:
        completed = subprocess.run(
            command, cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=EVALUATION_TIMEOUT
        )
        if completed.returncode not in {0, 1, 3} or not completed.stdout.strip():
            if mode != "offline" and any(marker in completed.stderr for marker in (
                "RateLimitError", "RESOURCE_EXHAUSTED", "Error code: 429"
            )):
                raise HTTPException(status_code=429, detail="Gemini quota exceeded. Retry later or disable live checks.")
            if "AuthenticationError" in completed.stderr:
                detail = "Gemini rejected the API key during the live evaluation."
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
