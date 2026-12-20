"""Completion interface shared by the Groq client and the evaluator."""

from typing import NotRequired, Protocol, TypedDict

from groq.types.chat import ChatCompletion, ChatCompletionMessageParam
from groq.types.chat.completion_create_params import ResponseFormat


class CompletionRequest(TypedDict):
    model: str
    messages: list[ChatCompletionMessageParam]
    max_tokens: NotRequired[int | None]
    response_format: NotRequired[ResponseFormat | None]


class CompletionEndpoint(Protocol):
    def create(
        self,
        *,
        model: str,
        messages: list[ChatCompletionMessageParam],
        max_tokens: int | None = None,
        response_format: ResponseFormat | None = None,
    ) -> ChatCompletion: ...


class ChatResource(Protocol):
    @property
    def completions(self) -> CompletionEndpoint: ...


class CompletionClient(Protocol):
    @property
    def chat(self) -> ChatResource: ...

    def close(self) -> None: ...
