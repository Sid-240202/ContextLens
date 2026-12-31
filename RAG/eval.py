"""Evaluate the indexed AI Risk Management PDF with python -m RAG.eval."""

# Let type hints refer to classes before Python loads them.
from __future__ import annotations

# Read command-line options such as the index folder and whether to run live checks.
import argparse
# Write the evaluation report in JSON format.
import json
# Calculate ranking discounts, select a timing percentile and handle missing scores.
import math
# Ignore differences in punctuation and spacing when checking for duplicate questions.
import re
# Close resources when evaluation ends, even if a check fails.
from contextlib import ExitStack
# Create records with named fields for test cases and recorded chats.
from dataclasses import dataclass
# Reuse the same scoring rule across questions.
from functools import cache
# Build and check file and folder paths.
from pathlib import Path
# mean calculates the average score. median finds the middle response time.
from statistics import mean, median
# Measure elapsed time for each test request.
from time import monotonic, perf_counter
from typing import TYPE_CHECKING
# Temporarily replace part of the pipeline to observe or isolate a test.
from unittest.mock import patch

# Check that extracted citations contain the expected fields and value types.
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .evaluation_budget import EvaluationBudget

# Provide test questions, sample conversations and judging instructions.
from . import config, prompts

# Keep the recorder available from RAG.eval for existing callers.
from .completion import CompletionClient, CompletionRecorder as CompletionRecorder

if TYPE_CHECKING:
    # Describe the system under test without loading its models here.
    from .pipeline import RAGPipeline


PDF = config.DEFAULT_DOCUMENT.name


@dataclass(frozen=True)
class RetrievalCase:
    """Pair a test question with the expected pages and a reference answer."""
    group: str
    question: str
    pages: tuple[str, ...]
    reference: str
    id: str
    category: str
    evidence: tuple[str, ...]


def load_cases(path=Path(__file__).with_name("evaluation_questions.json")):
    """Load the curated set. Evidence phrases are for review and never enter the query."""
    cases = []
    seen = set()
    for index, row in enumerate(json.loads(path.read_text(encoding="utf-8")), 1):
        row["pages"] = tuple(row["pages"])
        row["evidence"] = tuple(row["evidence"])
        case = RetrievalCase(**row)
        key = re.sub(r"[^a-z0-9]", "", case.question.casefold())
        if not key or key in seen:
            raise ValueError(f"Empty or duplicate question at row {index}")
        if case.id != f"NIST-{index:03d}" or case.group not in {"exact", "paraphrase"}:
            raise ValueError(f"Invalid ID or group at row {index}")
        if not case.category.strip() or not case.reference.strip():
            raise ValueError(f"Missing category or reference for {case.id}")
        if (not case.pages or len(set(case.pages)) != len(case.pages)
                or len(case.pages) != len(case.evidence)
                or any(not text.strip() for text in (*case.pages, *case.evidence))):
            raise ValueError(f"Invalid pages or evidence for {case.id}")
        seen.add(key)
        cases.append(case)
    if len(cases) != 150:
        raise ValueError("Expected 150 NIST questions")
    return tuple(cases)


FULL_CASES = load_cases()
RETRIEVAL_CASES = FULL_CASES[:6]


def rank_metrics(rows, expected_pages, k):
    """Check the first k results for expected pages. Count each page once and reward earlier
    matches."""
    expected = {(PDF, page) for page in expected_pages}
    seen = set()
    relevant_ranks = []
    for rank, row in enumerate(rows[:k], start=1):
        page = (row["source"], str(row["page"]))
        if page in expected and page not in seen:
            relevant_ranks.append(rank)
            seen.add(page)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(expected), k)))
    return {
        "hit": int(bool(relevant_ranks)),
        "top1": int(1 in relevant_ranks),
        "recall": len(seen) / len(expected),
        "mrr": 1 / relevant_ranks[0] if relevant_ranks else 0.0,
        "ndcg": sum(1 / math.log2(rank + 1) for rank in relevant_ranks) / ideal if ideal else 0.0,
    }


def score_retrieval_arm(rows, case, k, metrics=None):
    """Score one search method for one question and optionally judge the passage text."""
    scores = rank_metrics(rows, case.pages, k)
    if not metrics:
        return scores

    # Live text judgments are independent of page relevance.
    contexts = [row["text"] for row in rows[:k] if row["text"].strip()]
    for name, metric in metrics.items():
        value = metric.score(user_input=case.question, reference=case.reference,
                             retrieved_contexts=contexts).value if contexts else 0.0
        scores[name] = value if math.isfinite(value) else None
    return scores


def evaluate_retrieval(rag, source_rows, skip_reranker, metrics=None, *, cases=RETRIEVAL_CASES):
    """Compare the pages found before and after reranking and summarize results across
    questions."""
    metrics = metrics or {}
    results = []
    for case in cases:
        rag.memory.reset()
        source_rows.clear()
        timings = []
        if skip_reranker:
            start = perf_counter()
            rag.query(case.question, use_cache=False)
            timings.append((perf_counter() - start) * 1000)
        else:
            original_query = rag.query

            def isolated_query(*args, **kwargs):
                """Clear chat history so the first answer cannot influence the second."""
                rag.memory.reset()
                start = perf_counter()
                answer = original_query(*args, **kwargs)
                timings.append((perf_counter() - start) * 1000)
                return answer

            with patch.object(rag, "query", isolated_query):
                rag.compare_reranker(case.question)

        candidates = source_rows[0]
        hybrid = candidates[:5]
        result = {
            "id": case.id,
            "category": case.category,
            "subset": "original" if case in RETRIEVAL_CASES else "additional",
            "hybrid_query_ms": round(timings[0], 2),
            "question": case.question,
            "group": case.group,
            "expected_pages": case.pages,
            "hybrid_at_5": score_retrieval_arm(hybrid, case, 5, metrics),
            "hybrid_at_3": score_retrieval_arm(hybrid, case, 3, metrics),
            "candidate_pages": [row["page"] for row in candidates],
            "candidate_hit": bool(rank_metrics(candidates, case.pages, len(candidates))["hit"]),
            "hybrid_pages": [row["page"] for row in hybrid],
        }

        if not skip_reranker:
            rerank = source_rows[1][:3]
            result.update(
                reranked_query_ms=round(timings[-1], 2),
                rerank_at_3=score_retrieval_arm(rerank, case, 3, metrics),
                rerank_pages=[row["page"] for row in rerank],
            )
        results.append(result)

    arms = ["hybrid_at_5", "hybrid_at_3"]
    if not skip_reranker:
        arms.append("rerank_at_3")
    metric_names = ("hit", "top1", "recall", "mrr", "ndcg", *metrics)

    def averages(rows):
        """Average each ranking independently, excluding unavailable judge scores."""
        scores = {}
        for arm in arms:
            scores[arm] = {}
            for metric in metric_names:
                values = [r[arm][metric] for r in rows if r[arm][metric] is not None]
                scores[arm][metric] = mean(values) if values else None
        return scores

    summary = averages(results)
    if not skip_reranker:
        for group in ("exact", "paraphrase"):
            group_rows = [row for row in results if row["group"] == group]
            if not group_rows:
                continue
            deltas = [
                row["rerank_at_3"]["ndcg"] - row["hybrid_at_3"]["ndcg"]
                for row in group_rows
            ]
            summary[f"{group}_lift_at_3"] = {
                "wins": sum(delta > 1e-9 for delta in deltas),
                "ties": sum(abs(delta) <= 1e-9 for delta in deltas),
                "losses": sum(delta < -1e-9 for delta in deltas),
                "win_rate": mean(delta > 1e-9 for delta in deltas),
                "mean_ndcg_delta": mean(deltas),
                "moved_to_first": sum(
                    row["rerank_at_3"]["top1"] > row["hybrid_at_3"]["top1"]
                    for row in group_rows
                ),
            }
    breakdowns = {}
    for field in ("category", "group", "subset"):
        grouped = {}
        for row in results:
            grouped.setdefault(row[field], []).append(row)
        breakdowns[field] = {
            label: {"count": len(rows), **averages(rows)} for label, rows in grouped.items()
        }
    times = {"hybrid": latency_summary([r["hybrid_query_ms"] for r in results])}
    if not skip_reranker:
        times["reranked"] = latency_summary([r["reranked_query_ms"] for r in results])
    # A miss means no labelled page was found within the scoring cutoff.
    misses = {}
    for arm in arms:
        page_key = "rerank_pages" if arm == "rerank_at_3" else "hybrid_pages"
        cutoff = 5 if arm == "hybrid_at_5" else 3
        misses[arm] = [
            {"id": r["id"], "question": r["question"], "expected_pages": r["expected_pages"],
             "retrieved_pages": r[page_key][:cutoff], "candidate_hit": r["candidate_hit"]}
            for r in results if not r[arm]["hit"]
        ]
    return {"summary": summary, "cases": results, "breakdowns": breakdowns,
            "misses": misses, "latency_ms": times}


def latency_summary(samples):
    """Report the median response time and the time within which 95% of requests finished."""
    ordered = sorted(samples)
    return {
        "samples": len(ordered),
        "p50_ms": round(median(ordered), 3),
        "p95_ms": round(ordered[math.ceil(0.95 * len(ordered)) - 1], 3),
    }


def evaluate_system(rag, recorder, chat_message, repeats):
    """Check response times, answer reuse across conversations and handling of literal
    braces."""
    question = prompts.user_questions
    cold, cached = [], []

    def seed(topic):
        """Start each trial with a known conversation about the chosen topic."""
        rag.memory.reset()
        rag.memory.put(chat_message(role="user", content=topic))
        rag.memory.put(chat_message(role="assistant", content=prompts.CACHE_REPLY))

    def timed_query():
        """Return the answer and how many milliseconds it took."""
        start = perf_counter()
        answer = rag.query(question, show_sources=False)
        return answer, (perf_counter() - start) * 1000

    false_hits = 0
    missed_hits = 0
    for _ in range(repeats):
        rag.cache.clear()
        seed(prompts.CACHE_TOPIC)
        first, elapsed = timed_query()
        cold.append(elapsed)
        before = len(recorder.requests)
        seed(prompts.CACHE_TOPIC)
        repeated, elapsed = timed_query()
        cached.append(elapsed)
        missed_hits += int(len(recorder.requests) != before or repeated != first)
        seed(prompts.ALTERNATE_CACHE_TOPIC)
        different, _ = timed_query()
        false_hits += int(len(recorder.requests) != before + 1 or different == first)

    raw_context = prompts.BRACE_TEST_CONTEXT
    raw_question = prompts.BRACE_TEST_QUESTION
    content = rag._build_messages(raw_question, raw_context, [])[-1]["content"]
    return {
        "completion": "local stub",
        "cold_cache_miss": latency_summary(cold),
        "cache_hit": latency_summary(cached),
        "false_cache_hits": false_hits,
        "missed_expected_hits": missed_hits,
        "literal_braces_preserved": raw_context in content and raw_question in content,
        "passed": false_hits == missed_hits == 0 and raw_context in content and raw_question in content,
    }


class Citation(BaseModel):
    """Identify one cited document, page and optional passage number."""
    source: str
    page: str
    chunk: int | None


class CitationList(BaseModel):
    """Collect all references the judge finds in an answer."""
    citations: list[Citation]


@cache
def abstention_metric():
    """Create a yes-or-no check for whether the model declined to answer."""
    # Define a check with a fixed set of outcomes, such as yes or no.
    from ragas.metrics import DiscreteMetric

    return DiscreteMetric(
        name="abstained",
        allowed_values=["yes", "no"],
        prompt=prompts.ABSTENTION_PROMPT,
    )


def judge_answer(llm, question, answer, rows, history, faithfulness, *, follow_up=False):
    """Check support for the answer, citation matches and whether the model declined to
    answer. For follow-ups, also check consistency with earlier messages."""
    chunks = {
        index: {"source": row["source"], "page": str(row["page"]), "text": row["text"]}
        for index, row in enumerate(rows, start=1) if row["text"].strip()
    }
    abstained = abstention_metric().score(llm=llm, question=question, answer=answer).value == "yes"
    consistent = False
    if follow_up:
        # Define a check with a fixed set of outcomes, such as yes or no.
        from ragas.metrics import DiscreteMetric

        memory = DiscreteMetric(
            name="memory_consistent",
            prompt=prompts.MEMORY_PROMPT,
        )
        consistent = memory.score(
            llm=llm, history=history, question=question, answer=answer, chunks=chunks
        ).value == "pass"

    extracted = llm.generate(
        prompts.CITATION_PROMPT.format(answer=answer, chunks=chunks),
        response_model=CitationList,
    )
    citations = extracted.citations
    contexts = [chunk["text"] for chunk in chunks.values()]
    score = faithfulness.score(user_input=question, response=answer,
                               retrieved_contexts=contexts).value if contexts and answer.strip() else math.nan
    retrieved = {(row["source"], row["page"], i) for i, row in chunks.items()}
    valid_citations = sum((c.source, c.page, c.chunk) in retrieved for c in citations)
    verdicts = {"abstained": abstained, "memory_consistent": consistent}
    return {
        "answer": answer,
        "faithfulness": score if math.isfinite(score) else None,
        "citation_accuracy": valid_citations / len(citations) if citations else None,
        "citation_count": len(citations),
        **verdicts,
        "judge_details": {**extracted.model_dump(), **verdicts},
    }


def evaluate_generation(
    rag: RAGPipeline, client: CompletionClient, judge_model: str, source_rows, llm, faithfulness_metric,
    *, cases=RETRIEVAL_CASES,
):
    """Test live answers on supported questions, questions with missing evidence and a
    follow-up."""
    recorder = CompletionRecorder(client.chat.completions)
    rag.client = recorder

    def run(question, *, follow_up=False):
        """Ask and score one question, keeping earlier messages only for a follow-up."""
        if not follow_up:
            rag.memory.reset()
        source_rows.clear()
        answer = rag.query(question, use_cache=False)
        history = recorder.requests[-1][1:-1]
        result = judge_answer(
            llm, question, answer, source_rows[-1], history, faithfulness_metric,
            follow_up=follow_up,
        )
        return {"question": question, "history_messages": len(history), **result}

    # The reported rates measure observed abstention. Targets are 0 and 1 respectively.
    answerable = [run(case.question) for case in cases]
    unanswerable = [run(question) for question in prompts.ABSTENTION_QUESTIONS]
    first = run(prompts.MEMORY_QUESTIONS[0])
    follow_up = run(prompts.MEMORY_QUESTIONS[1], follow_up=True)
    follow_up["expected_history_sent"] = recorder.requests[-1][1:-1] == [
        {"role": "user", "content": prompts.MEMORY_QUESTIONS[0]},
        {"role": "assistant", "content": first["answer"]},
    ]
    faithfulness = [row["faithfulness"] for row in answerable if row["faithfulness"] is not None]
    return {
        "judge_model": judge_model,
        "mean_faithfulness_on_claims": mean(faithfulness) if faithfulness else None,
        "answerable_abstention_rate": mean(row["abstained"] for row in answerable),
        "mean_citation_accuracy_on_answerable": mean(row["citation_accuracy"] or 0 for row in answerable),
        "citation_coverage_on_answerable": mean(row["citation_count"] > 0 for row in answerable),
        "unanswerable_abstention_rate": mean(row["abstained"] for row in unanswerable),
        "memory_passed": follow_up["expected_history_sent"] and follow_up["memory_consistent"],
        "answerable": answerable,
        "unanswerable": unanswerable,
        "memory": [first, follow_up],
    }


class AnswerScores(BaseModel):
    """Each score is a fraction from zero to one."""
    model_config = ConfigDict(extra="forbid", strict=True)
    relevance: float = Field(ge=0, le=1)
    faithfulness: float = Field(ge=0, le=1)
    citation_accuracy: float = Field(ge=0, le=1)


def evaluate_answers(rag, client, judge, judge_model, source_rows, cases, results):
    """Generate one answer and obtain all three scores in one extra request."""
    rag.client = client
    for case in cases:
        rag.memory.reset()
        source_rows.clear()
        answer = rag.query(case.question, use_cache=False)
        evidence = [{key: row[key] for key in ("source", "page", "text")}
                    for row in source_rows[-1]]
        data = dict(question=case.question, reference=case.reference, answer=answer, evidence=evidence)
        response = judge.chat.completions.create(
            model=judge_model, max_tokens=512, response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": prompts.COMBINED_JUDGE_PROMPT},
                {"role": "user", "content": json.dumps(data)},
            ],
        )
        scores = AnswerScores.model_validate_json(response.choices[0].message.content or "")
        results.append({"id": case.id, "question": case.question, "answer": answer, **scores.model_dump()})
    return dict(status="complete", judge_model=judge_model, answerable=results,
                **{"mean_" + k: mean(row[k] for row in results) for k in AnswerScores.model_fields})


def run_live(report, rag, source_rows, cases, args, budget, resources):
    """Keep retrieval available even when Gemini runs out of quota mid-evaluation."""
    from .completion import gemini_client

    client = resources.enter_context(gemini_client(budget=budget))
    judge = resources.enter_context(gemini_client(budget=budget))
    model = args.judge_model or rag.llm_model
    partial = []
    try:
        if args.live:
            report["generation"] = evaluate_answers(rag, client, judge, model, source_rows, cases, partial)
        else:
            from ragas.llms import llm_factory
            from ragas.metrics.collections import ContextPrecisionWithReference, ContextRecall, Faithfulness

            llm = llm_factory(model, provider="openai", client=judge)
            metrics = {"context_precision": ContextPrecisionWithReference(llm=llm),
                       "context_recall": ContextRecall(llm=llm)}
            report["retrieval"] = evaluate_retrieval(
                rag, source_rows, args.skip_reranker, metrics, cases=cases
            )
            report["generation"] = evaluate_generation(
                rag, client, model, source_rows, llm, Faithfulness(llm=llm), cases=cases
            )
    except Exception as exc:
        # The SDK and Ragas wrap rate-limit errors differently.
        if not budget.paused:
            if budget.last_path:
                budget.last_path.unlink(missing_ok=True)
            if isinstance(exc, ValidationError):
                budget.paused = "Invalid judge scores."
            else:
                raise
        report["generation"] = dict(status="paused", reason=budget.paused, answerable=partial)
        return False
    return True


def main():
    """Read the options, open the saved index, run the selected checks and print a JSON
    report."""
    started = monotonic()
    # Use the same candidate limit as chat unless the caller overrides it.
    from . import pipeline

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--top-k", type=int, default=config.DEFAULT_TOP_K,
        help=f"Candidate page limit before reranking (minimum 5, default %(default)s, "
             f"tested values {config.TOP_K_OPTIONS})",
    )
    parser.add_argument("--benchmark", choices=("quick", "full"), default="quick",
                        help="Run the original 6 questions or all 150 NIST questions")
    parser.add_argument("--passages-per-page", type=int, choices=(1, 2), default=config.DEFAULT_PASSAGES_PER_PAGE)
    parser.add_argument("--leaf-size", type=int, choices=sorted(config.CHUNK_PRESETS),
                        default=config.CHUNK_SIZES[-1])
    parser.add_argument("--chunk-overlap", type=int, default=config.CHUNK_OVERLAP)
    parser.add_argument("--index-dir", type=Path)
    parser.add_argument("--embedding-model", default=None)
    parser.add_argument("--reranker-model", default=config.COLBERT_MODEL)
    parser.add_argument("--skip-reranker", action="store_true", help="Run only the hybrid retrieval arm")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--live", action="store_true", help="One answer and one combined judge per question")
    modes.add_argument("--comprehensive", action="store_true", help="Run detailed Ragas checks")
    parser.add_argument("--max-requests", type=int, default=12, help="Hard cap per run, including retries")
    parser.add_argument("--no-cache", action="store_true",
                        help="Run live checks without reading or writing cached Gemini responses")
    parser.add_argument("--token-budget", type=int, default=config.DEFAULT_TOKEN_BUDGET,
                        help="Estimated input plus output token budget per live run (default: %(default)s)")
    parser.add_argument("--rpm", type=int, default=5, help="Maximum Gemini requests per minute")
    parser.add_argument("--web-timeout", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--judge-model", help="Gemini judge model, defaults to the pipeline model")
    parser.add_argument("--repeats", type=int, default=10, help="Number of cache timing trials")
    args = parser.parse_args()
    cases = FULL_CASES if args.benchmark == "full" else RETRIEVAL_CASES
    if args.token_budget < 1:
        parser.error("--token-budget must be positive")
    if args.max_requests < 1 or args.rpm < 1:
        parser.error("--max-requests and --rpm must be positive")
    mode = "live" if args.live else "comprehensive" if args.comprehensive else "offline"
    if not 0 <= args.chunk_overlap < args.leaf_size:
        parser.error("--chunk-overlap must be nonnegative and smaller than the leaf size")
    if args.top_k < 5:
        parser.error("--top-k must be at least 5 for the hybrid@5 comparison")
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")

    # Keep pipeline output out of the JSON report.
    from rich.console import Console

    index_dir = (args.index_dir or config.DEFAULT_INDEX_DIR).expanduser()
    if index_dir.resolve() == config.DEFAULT_INDEX_DIR.resolve() and (
        config.CHUNK_PRESETS[args.leaf_size] != config.CHUNK_SIZES
        or args.chunk_overlap != config.CHUNK_OVERLAP
        or (args.embedding_model or config.DEFAULT_EMBEDDING) != config.DEFAULT_EMBEDDING
    ):
        parser.error("Use a separate --index-dir for experiments to preserve the chat index.")
    if not all((index_dir / name).is_file() for name in ("docstore.json", "nodes.pkl")):
        parser.error(f"Expected an existing, trusted PDF index at {index_dir}")

    source_rows = []
    recorder = CompletionRecorder()
    with (
        ExitStack() as resources,
        patch.object(pipeline, "console", Console(stderr=True, quiet=True)),
        patch.object(pipeline, "_print_sources", side_effect=lambda docs, method: source_rows.append(docs)),
    ):
        settings = {
            "use_reranker": not args.skip_reranker,
            "embedding_model": args.embedding_model or config.DEFAULT_EMBEDDING,
            "reranker_model": args.reranker_model,
            "passages_per_page": args.passages_per_page,
            "chunk_sizes": config.CHUNK_PRESETS[args.leaf_size],
            "chunk_overlap": args.chunk_overlap,
            "top_k": args.top_k,
        }
        with patch.object(pipeline, "gemini_client", return_value=recorder):
            rag = pipeline.RAGPipeline(**settings)
        rag.ingest([], index_dir=index_dir)
        if PDF not in {node.metadata.get("file_name") for node in rag.nodes}:
            parser.error(f"Retrieval labels require an index containing {PDF}")
        indexed_pages = {str(node.metadata.get("page_label") or node.metadata.get("page"))
                         for node in rag.nodes if node.metadata.get("file_name") == PDF}
        missing = {page for case in cases for page in case.pages} - indexed_pages
        if missing:
            parser.error(f"Missing labelled pages in index: {sorted(missing)}")
        rag.client = recorder
        report = {
            "benchmark": args.benchmark,
            "question_count": len(cases),
            "reranker_model": args.reranker_model if rag.use_reranker else None,
            "passage_preparation_ms": round(rag.passage_preparation_ms, 2),
            "index": str(index_dir.resolve()),
            "source": PDF,
            "passages_per_page": args.passages_per_page,
            "leaf_size": args.leaf_size,
            "chunk_sizes": settings["chunk_sizes"],
            "chunk_overlap": args.chunk_overlap,
            "embedding_model": settings["embedding_model"],
            "top_k": args.top_k,
            "reranker_enabled": not args.skip_reranker,
            "retrieval": evaluate_retrieval(rag, source_rows, args.skip_reranker, cases=cases),
            "system": evaluate_system(rag, recorder, pipeline.ChatMessage, args.repeats),
        }
        report["mode"] = mode
        if mode != "offline":
            deadline = started + args.web_timeout - 65 if args.web_timeout else None
            budget = EvaluationBudget(index_dir / ".evaluation_cache", args.max_requests, args.rpm, deadline,
                                      token_budget=args.token_budget, use_cache=not args.no_cache)
            report["usage"] = budget.usage
            if not run_live(report, rag, source_rows, cases, args, budget, resources):
                print(json.dumps(report, indent=2))
                return 3
        else:
            report["generation"] = {"status": "skipped", "reason": "Offline evaluation"}

    print(json.dumps(report, indent=2))
    return 0 if report["system"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
