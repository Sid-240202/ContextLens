"""Meter Gemini requests from both the evaluator and Ragas, including SDK retries."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from threading import Lock
from typing import TypedDict

import httpx

from .config import DEFAULT_TOKEN_BUDGET


def estimate_request_tokens(body):
    """Allow for prompt text, message formatting and the requested output before sending."""
    output = body.get("max_completion_tokens") or body.get("max_tokens") or 1024
    # A local heuristic for English prompts, including JSON schemas. Gemini may count differently.
    size = len(json.dumps(body, ensure_ascii=False).encode("utf-8"))
    return (size + 2) // 3 + output


class EvaluationUsage(TypedDict):
    requests: int
    limit: int
    token_budget: int
    cache_enabled: bool
    cache_hits: int
    cache_misses: int
    cache_hit_ratio: float | None
    estimated_tokens_saved: int
    cached_missing_usage: int
    input_tokens: int
    output_tokens: int
    total_tokens: int
    missing_usage: int


class EvaluationBudget:
    """Share a per-run request cap and a persistent response cache across both clients."""

    def __init__(self, directory: Path, limit: int, rpm: int, deadline=None, *,
                 token_budget: int = DEFAULT_TOKEN_BUDGET, use_cache: bool = True):
        if token_budget < 1:
            raise ValueError("Token budget must be positive.")
        self.directory = directory
        self.use_cache = use_cache
        self.limit = limit
        self.interval = 60 / rpm
        self.deadline = deadline
        self.next_request = 0.0
        self.lock = Lock()
        self.paused = ""
        self.usage = EvaluationUsage(requests=0, limit=limit, token_budget=token_budget, cache_enabled=use_cache,
                          cache_hits=0, cache_misses=0, cache_hit_ratio=None,
                          estimated_tokens_saved=0, cached_missing_usage=0, input_tokens=0,
                          output_tokens=0, total_tokens=0, missing_usage=0)
        self.last_path = None

    def client(self):
        """Use a separate connection pool for each SDK client."""
        return httpx.Client(transport=MeteredTransport(self), timeout=45)

    def pause(self, reason):
        """Block further requests, including retries made inside the judging library."""
        self.paused = reason
        return httpx.Response(429, json={"error": {"message": reason}})

    def lookup(self, path):
        """Count one lookup per prompt, independent of network retries and rate limits."""
        data = None
        if path.is_file():
            try:
                data = json.loads(path.read_bytes())
            except (FileNotFoundError, ValueError):
                pass  # A removed or interrupted entry can be regenerated.
        stats = self.usage
        if data is None:
            stats["cache_misses"] += 1
        else:
            stats["cache_hits"] += 1
        stats["cache_hit_ratio"] = stats["cache_hits"] / (stats["cache_hits"] + stats["cache_misses"])
        if data is not None:
            usage = data.get("usage") or {}
            tokens = usage.get("total_tokens")
            if tokens is None and usage.get("prompt_tokens") is not None and usage.get("completion_tokens") is not None:
                tokens = usage["prompt_tokens"] + usage["completion_tokens"]
            if tokens is None:
                stats["cached_missing_usage"] += 1
            else:
                stats["estimated_tokens_saved"] += tokens
        return data

    def send(self, request, transport):
        """Reuse exact model inputs or reserve one request before sending anything."""
        with self.lock:
            if self.paused:
                return self.pause(self.paused)
            body = json.loads(request.read())
            payload = json.dumps(body, sort_keys=True)
            key = hashlib.sha256((str(request.url) + payload).encode()).hexdigest()
            path = self.directory / (key + ".json")
            if self.use_cache:
                self.last_path = path
                cached = self.lookup(path)
                if cached is not None:
                    return httpx.Response(200, json=cached)
            if self.usage["missing_usage"]:
                return self.pause("Gemini omitted token usage. Paused to avoid unmetered requests.")
            remaining = self.usage["token_budget"] - self.usage["total_tokens"]
            estimate = estimate_request_tokens(body)
            if remaining < estimate:
                return self.pause(
                    f"Token budget too low for the next request (estimated {estimate}, "
                    f"{max(0, remaining)} remaining). Resume with at least {estimate} tokens."
                )
            retried = False
            while True:
                if self.usage["requests"] >= self.limit:
                    return self.pause("Request budget reached.")
                now = time.monotonic()
                if self.deadline and max(now, self.next_request) >= self.deadline:
                    return self.pause("Web evaluation time limit approaching.")
                if self.next_request > now:
                    time.sleep(self.next_request - now)
                self.usage["requests"] += 1
                self.next_request = time.monotonic() + self.interval
                response = transport.handle_request(request)
                if response.status_code != 429:
                    break
                response.close()
                wait = response.headers.get("retry-after", "")
                if retried or not wait.isdigit() or int(wait) > 60:
                    return self.pause("Gemini quota exceeded. Wait for quota to reset.")
                retried = True
                self.next_request = max(self.next_request, time.monotonic() + int(wait))

            if response.status_code != 200:
                return response
            # Store response bodies only. Never persist request headers or credentials.
            try:
                response.read()
                data = response.json()
            finally:
                response.close()
            usage = data.get("usage") or {}
            incoming = usage.get("prompt_tokens") or 0
            outgoing = usage.get("completion_tokens") or 0
            self.usage["input_tokens"] += incoming
            self.usage["output_tokens"] += outgoing
            self.usage["total_tokens"] += usage.get("total_tokens") or incoming + outgoing
            if usage.get("total_tokens") is None and (
                usage.get("prompt_tokens") is None or usage.get("completion_tokens") is None
            ):
                self.usage["missing_usage"] += 1
            choices = data.get("choices") or []
            if self.use_cache and choices and choices[0].get("finish_reason") == "stop" and choices[0].get("message", {}).get("content"):
                self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=self.directory, delete=False) as tmp:
                    tmp.write(json.dumps(data).encode())
                os.replace(tmp.name, path)
            return httpx.Response(200, json=data)


class MeteredTransport(httpx.BaseTransport):
    """Route SDK traffic through the evaluation budget before reaching the network."""

    def __init__(self, budget):
        self.budget = budget
        self.transport = httpx.HTTPTransport(retries=0)

    def handle_request(self, request):
        return self.budget.send(request, self.transport)

    def close(self):
        self.transport.close()
