"""Meter Gemini requests from both the evaluator and Ragas, including SDK retries."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from threading import Lock

import httpx


class EvaluationBudget:
    """Share a per-run request cap and a persistent response cache across both clients."""

    def __init__(self, directory: Path, limit: int, rpm: int, deadline=None):
        self.directory = directory
        self.limit = limit
        self.interval = 60 / rpm
        self.deadline = deadline
        self.next_request = 0.0
        self.lock = Lock()
        self.paused = ""
        self.usage = dict(requests=0, limit=limit, cache_hits=0, input_tokens=0,
                          output_tokens=0, total_tokens=0, missing_usage=0)
        self.last_path = None

    def client(self):
        """Use a separate connection pool for each SDK client."""
        return httpx.Client(transport=MeteredTransport(self), timeout=45)

    def pause(self, reason):
        """Block further requests, including retries made inside the judging library."""
        self.paused = reason
        return httpx.Response(429, json={"error": {"message": reason}})

    def send(self, request, transport):
        """Reuse exact model inputs or reserve one request before sending anything."""
        with self.lock:
            if self.paused:
                return self.pause(self.paused)
            payload = json.dumps(json.loads(request.read()), sort_keys=True)
            key = hashlib.sha256((str(request.url) + payload).encode()).hexdigest()
            path = self.directory / (key + ".json")
            self.last_path = path
            if path.is_file():
                self.usage["cache_hits"] += 1
                return httpx.Response(200, json=json.loads(path.read_bytes()))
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
            if not usage:
                self.usage["missing_usage"] += 1
            choices = data.get("choices") or []
            if choices and choices[0].get("finish_reason") == "stop" and choices[0].get("message", {}).get("content"):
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
