"""Prepare cited context and ask the configured chat client for an answer."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

# Use the same page labels for search, citations and the evaluation report.
from . import prompts
from .completion import CompletionClient
from .retrieval import _source_page


@dataclass
class AnswerGenerator:
    """Format questions and supporting evidence for the selected chat model."""

    system_prompt: str
    llm_model: str
    max_tokens: int

    @staticmethod
    def prompt_history(memory) -> List[Dict[str, str]]:
        """Collect recent messages with speaker labels so the model can follow the conversation."""
        history: List[Dict[str, str]] = []
        for msg in memory.get():
            role = str(msg.role.value if hasattr(msg.role, "value") else msg.role)
            if role not in {"system", "user", "assistant"}:
                role = "user"
            if msg.content:
                history.append({"role": role, "content": msg.content})
        return history

    def build_messages(
        self, question: str, context_text: str, history: List[Dict[str, str]]
    ) -> List[Dict[str, str]]:
        """Combine the instructions, conversation, supporting passages and question in reading
        order."""
        return [
            {"role": "system", "content": self.system_prompt},
            *history,
            {
                "role": "user",
                "content": prompts.user_prompt.format(context=context_text, question=question),
            },
        ]

    @staticmethod
    def build_context(final_nodes, fusion_scores, reranked, show_sources):
        """Number passages for citations and optionally collect rows for the source table."""
        context_parts: List[str] = []
        source_rows: List[Dict[str, Any]] = []
        for idx, item in enumerate(final_nodes, start=1):
            text = item.node.get_content()
            chunk_text = text.strip()
            source, page = _source_page(item)
            source = source or "N/A"
            if page is None:
                page = "-"
            if chunk_text:
                context_parts.append(
                    f"[Chunk {idx}] [Source: {source}, Page: {page}]\n{chunk_text}"
                )
            if show_sources:
                source_rows.append(
                    {
                        "text": text,
                        "source": source,
                        "page": page,
                        "word_count": len(text.split()),
                        "fusion_score": fusion_scores.get(item.node_id),
                        "rerank_score": item.score if reranked else None,
                    }
                )
        context_text = "\n\n".join(context_parts) if context_parts else "No relevant context found."

        return context_text, source_rows

    def generate(self, client: CompletionClient, question, context_text, history) -> str:
        """Send the prompt to the current client, which can be a local evaluation recorder."""
        messages = self.build_messages(question, context_text, history)
        response = client.chat.completions.create(
            model=self.llm_model,
            messages=messages,  # type: ignore[arg-type]
            max_tokens=self.max_tokens,
        )

        return (response.choices[0].message.content or "").strip()
