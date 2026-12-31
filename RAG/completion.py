"""Completion interface shared by the Gemini client and the evaluator."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import NotRequired, TypeAlias, TypedDict, Unpack

from openai import OpenAI
from openai.resources.chat.completions import Completions

from openai.types.chat import ChatCompletion, ChatCompletionMessage, ChatCompletionMessageParam
from openai.types.chat.chat_completion import Choice


from .config import DEFAULT_MODEL as DEFAULT_MODEL

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


def gemini_client(*, budget=None) -> OpenAI:
    """Use Google's compatible endpoint for chat and for the separate Ragas judge."""
    key = os.getenv("GEMINI_API_KEY", "").strip() or os.getenv("GEMENI_API_KEY", "").strip()
    if not key:
        raise ValueError("Set GEMINI_API_KEY or GEMENI_API_KEY in .env before using Gemini.")
    if budget is not None:
        return OpenAI(api_key=key, base_url=GEMINI_BASE_URL, http_client=budget.client(),
                      timeout=45, max_retries=0)
    return OpenAI(api_key=key, base_url=GEMINI_BASE_URL, timeout=60, max_retries=1)


class CompletionRequest(TypedDict):
    model: str
    messages: list[ChatCompletionMessageParam]
    max_tokens: NotRequired[int | None]


@dataclass(frozen=True)
class RecordedChat:
    """Give the recorder the same chat interface as the live client."""
    completions: CompletionRecorder


class CompletionRecorder:
    """Save the messages sent for each answer so tests can check what the model received."""

    def __init__(self, delegate: Completions | CompletionRecorder | None = None) -> None:
        """Start an empty request log and optionally connect the recorder to a live client."""
        self.delegate = delegate
        self.requests: list[list[ChatCompletionMessageParam]] = []
        self.chat = RecordedChat(completions=self)

    def create(self, **kwargs: Unpack[CompletionRequest]) -> ChatCompletion:
        """Record the request, then return a numbered test reply or forward the request to Gemini."""
        self.requests.append(kwargs["messages"])
        if self.delegate is not None:
            return self.delegate.create(**kwargs)
        message = ChatCompletionMessage(
            role="assistant", content=f"Local completion {len(self.requests)}"
        )
        return ChatCompletion(
            id=f"local-{len(self.requests)}",
            choices=[Choice(finish_reason="stop", index=0, message=message)],
            created=0,
            model=kwargs["model"],
            object="chat.completion",
        )

    def close(self) -> None:
        """Allow normal client cleanup. The caller manages any live connection."""


# The live SDK and the evaluator both provide chat.completions.create().
CompletionClient: TypeAlias = OpenAI | CompletionRecorder
