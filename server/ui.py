"""Gradio chat interface for the local RAG API."""

from functools import partial
import os

import gradio as gr
import httpx

from .backend import EVALUATION_TIMEOUT, MAX_HISTORY_MESSAGES


def api_url():
    return os.environ.get("RAG_API_URL", "http://127.0.0.1:8000").rstrip("/")


def chat(question, history, *, base_url=None):
    turns = []
    for turn in history[-MAX_HISTORY_MESSAGES:]:
        content = turn["content"]
        if isinstance(content, list):
            content = "\n".join(
                block["text"]
                for block in content
                if isinstance(block, dict) and block.get("type") == "text"
            )
        if isinstance(content, str) and content and turn["role"] in {"user", "assistant"}:
            turns.append({"role": turn["role"], "content": content})

    try:
        response = httpx.post(
            f"{base_url or api_url()}/chat",
            json={"question": question, "history": turns},
            timeout=httpx.Timeout(90.0, connect=5.0),
            trust_env=base_url is None,
        )
        response.raise_for_status()
    except httpx.TimeoutException as exc:
        raise gr.Error("The RAG API timed out.") from exc
    except httpx.RequestError as exc:
        raise gr.Error("Cannot reach the RAG API. Check that the backend is running.") from exc
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 422:
            raise gr.Error("Enter a question between 1 and 8,000 characters.") from exc
        if exc.response.status_code == 429:
            raise gr.Error("Gemini quota exceeded. Retry later.") from exc
        if exc.response.status_code == 502:
            raise gr.Error("Gemini could not answer. Check the backend configuration.") from exc
        raise gr.Error("The RAG API could not answer this question.") from exc
    return response.json()["answer"]


def summarize_evaluation(report):
    retrieval = report["retrieval"]["summary"]
    system = report["system"]
    generation = report["generation"]
    lines = [
        f"### Retrieval · {report.get('question_count', 6)} questions",
        "| Ranking | Hit rate | Recall | Top 1 | MRR | NDCG |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, label in (
        ("hybrid_at_5", "Hybrid @5"),
        ("hybrid_at_3", "Hybrid @3"),
        ("rerank_at_3", "Reranked @3"),
    ):
        if key in retrieval:
            score = retrieval[key]
            lines.append(
                f"| {label} | {score['hit']:.0%} | {score['recall']:.0%} | "
                f"{score['top1']:.0%} | {score['mrr']:.3f} | {score['ndcg']:.3f} |"
            )
    arm = "rerank_at_3" if "rerank_at_3" in retrieval else "hybrid_at_3"
    for group, title in (("subset", "Question set"), ("category", "Topic"), ("group", "Question type")):
        rows = report["retrieval"].get("breakdowns", {}).get(group, {})
        if not rows:
            continue
        lines.extend(["", f"| {title} @3 | Questions | Hit | Recall | MRR | nDCG |",
                      "| --- | ---: | ---: | ---: | ---: | ---: |"])
        for name, row in rows.items():
            score = row[arm]
            lines.append(
                f"| {name} | {row['count']} | {score['hit']:.1%} | {score['recall']:.1%} | "
                f"{score['mrr']:.3f} | {score['ndcg']:.3f} |"
            )
    for method, timing in report["retrieval"].get("latency_ms", {}).items():
        lines.extend(["", f"{method.title()} query time · p50 {timing['p50_ms']:.2f} ms "
                      f"· p95 {timing['p95_ms']:.2f} ms"])
    if "exact_lift_at_3" in retrieval:
        lines.extend([
            "",
            "**Reranker lift by NDCG @3**",
            "",
            "| Question type | Wins | Ties | Losses | Mean NDCG change |",
            "| --- | ---: | ---: | ---: | ---: |",
        ])
        for group, label in (("exact", "Exact-term"), ("paraphrase", "Paraphrase")):
            lift = retrieval[f"{group}_lift_at_3"]
            lines.append(
                f"| {label} | {lift['wins']} | {lift['ties']} | {lift['losses']} | "
                f"{lift['mean_ndcg_delta']:+.3f} |"
            )

    lines.extend([
        "",
        "### System and cache",
        "| Cache path | p50 | p95 |",
        "| --- | ---: | ---: |",
    ])
    for key, label in (("cold_cache_miss", "Miss"), ("cache_hit", "Hit")):
        timing = system[key]
        lines.append(f"| {label} | {timing['p50_ms']:.2f} ms | {timing['p95_ms']:.2f} ms |")
    lines.extend([
        "",
        "Latency uses a local completion stub.",
        f"- False cache hits — {system['false_cache_hits']}",
        f"- Missed expected cache hits — {system['missed_expected_hits']}",
        f"- Literal braces in prompts — {'Passed' if system['literal_braces_preserved'] else 'Failed'}",
        "",
        "### Generation and grounding",
    ])
    if "usage" in report:
        usage = report["usage"]
        lines.extend([
            f"Gemini requests used {usage['requests']} of {usage['limit']} · Cached responses {usage['cache_hits']}",
            f"Reported tokens · Input {usage['input_tokens']} · Output {usage['output_tokens']} · Total {usage['total_tokens']}",
        ])
        if usage['missing_usage']:
            lines.append(f"Token counts unavailable for {usage['missing_usage']} responses.")
    if generation.get("status") == "paused":
        lines.append(f"**Paused.** {generation['reason']} Run again with the same settings to resume.")
        if report["mode"] == "live":
            lines.append(f"Scored {len(generation['answerable'])} answers so far.")
    elif report.get("mode") == "live":
        lines.extend([
            "**Combined Gemini assessment**",
            f"- Relevance — {generation['mean_relevance']:.1%}",
            f"- Faithfulness — {generation['mean_faithfulness']:.1%}",
            f"- Citation accuracy — {generation['mean_citation_accuracy']:.1%}",
        ])
    elif generation.get("status") == "skipped":
        lines.append("Skipped. Enable live Gemini checks to measure this section.")
    else:
        faithfulness = generation["mean_faithfulness_on_claims"]
        faithfulness_score = f"{faithfulness:.0%}" if faithfulness is not None else "No claims scored"
        lines.extend([
            f"- Faithfulness — {faithfulness_score}",
            f"- Citation accuracy — {generation['mean_citation_accuracy_on_answerable']:.0%}",
            f"- Citation coverage — {generation['citation_coverage_on_answerable']:.0%}",
            f"- Abstention on unanswerable questions — {generation['unanswerable_abstention_rate']:.0%}",
            f"- Abstention on answerable questions — {generation['answerable_abstention_rate']:.0%}",
            f"- Follow-up memory — {'Passed' if generation['memory_passed'] else 'Failed'}",
        ])
    return "\n".join(lines)


def evaluate(reranker, live, benchmark="quick", max_requests=12, rpm=5, *, base_url=None):
    mode = live if isinstance(live, str) else ("live" if live else "offline")
    try:
        response = httpx.post(
            f"{base_url or api_url()}/evaluations",
            json={"reranker": reranker, "mode": mode, "benchmark": benchmark,
                  "max_requests": max_requests, "rpm": rpm},
            timeout=httpx.Timeout(EVALUATION_TIMEOUT + 15, connect=5.0),
            trust_env=base_url is None,
        )
        response.raise_for_status()
    except httpx.TimeoutException as exc:
        raise gr.Error("The evaluation timed out.") from exc
    except httpx.RequestError as exc:
        raise gr.Error("Cannot reach the RAG API. Check that the backend is running.") from exc
    except httpx.HTTPStatusError as exc:
        try:
            detail = exc.response.json()["detail"]
        except (ValueError, KeyError, TypeError):
            detail = "The evaluation failed."
        raise gr.Error(detail) from exc
    report = response.json()
    return summarize_evaluation(report), report


def build_ui(*, base_url=None):
    with gr.Blocks(title="AI Risk Management") as demo:
        gr.Markdown("# AI Risk Management")
        with gr.Tab("Chat"):
            gr.ChatInterface(
                fn=partial(chat, base_url=base_url),
                api_name="chat",
                description="Ask a question about the indexed PDF and follow up in the same chat.",
                examples=["What are the four AI risk management functions?"],
                cache_examples=False,
            )
        with gr.Tab("Evaluation"):
            gr.Markdown("Measure retrieval, generation, and cache behavior on the indexed PDF.")
            benchmark = gr.Radio(
                choices=[("Quick (6 questions)", "quick"), ("Full (150 questions)", "full")],
                value="quick", label="Benchmark",
                info="For full live checks run python -m RAG.eval --benchmark full --live from the CLI.",
            )
            reranker = gr.Checkbox(label="Compare hybrid retrieval with reranking", value=True)
            mode = gr.Radio(
                choices=[("Offline retrieval (0 calls)", "offline"),
                         ("Live answers (up to 12 calls for six questions)", "live"),
                         ("Comprehensive Ragas (about 135 calls before caching)", "comprehensive")],
                label="Evaluation mode", value="offline",
                info="Live modes send questions and evidence to Gemini. Responses are cached locally. "
                     "Rerun to resume. Each run has its own budget.",
            )
            max_requests = gr.Slider(1, 150, value=12, step=1, label="Maximum Gemini requests per run")
            rpm = gr.Slider(1, 60, value=5, step=1, label="Maximum requests per minute")
            run = gr.Button("Run evaluation", variant="primary")
            summary = gr.Markdown()
            with gr.Accordion("Detailed results", open=False):
                details = gr.JSON(label="Evaluation report")
            run.click(
                partial(evaluate, base_url=base_url),
                [reranker, mode, benchmark, max_requests, rpm],
                [summary, details],
                api_name="evaluate",
            )
    return demo


if __name__ == "__main__":
    build_ui().launch(server_name="127.0.0.1", server_port=7860, share=False)
