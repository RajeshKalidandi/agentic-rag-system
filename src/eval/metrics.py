"""Metrics calculation for evaluation results."""

import statistics
from typing import Any, Dict, List

from src.models.schemas import EvaluationMetrics


def calculate_metrics(results: List[Dict[str, Any]]) -> EvaluationMetrics:
    """Calculate evaluation metrics from individual query results.

    Args:
        results: List of evaluation result dictionaries from harness

    Returns:
        EvaluationMetrics with aggregated statistics
    """
    if not results:
        return EvaluationMetrics(
            faithfulness=0.0,
            answer_relevance=0.0,
            retrieval_precision_at_k=0.0,
            retrieval_recall=0.0,
            avg_cost_usd=0.0,
            p50_latency_ms=0,
            p95_latency_ms=0,
            hallucination_rate=0.0,
            citation_coverage=0.0,
        )

    # Aggregate scores
    faithfulness_scores = [r.get("faithfulness", 0.0) for r in results]
    relevance_scores = [r.get("relevance", 0.0) for r in results]
    precision_scores = [r.get("retrieval_precision", 0.0) for r in results]
    recall_scores = [r.get("retrieval_recall", 0.0) for r in results]
    costs = [r.get("cost_usd", 0.0) for r in results]
    latencies = [r.get("latency_ms", 0) for r in results]
    hallucination_flags = [r.get("has_hallucination", False) for r in results]
    coverage_scores = [r.get("citation_coverage", 0.0) for r in results]

    # Calculate statistics
    avg_faithfulness = statistics.mean(faithfulness_scores) if faithfulness_scores else 0.0
    avg_relevance = statistics.mean(relevance_scores) if relevance_scores else 0.0
    avg_precision = statistics.mean(precision_scores) if precision_scores else 0.0
    avg_recall = statistics.mean(recall_scores) if recall_scores else 0.0
    avg_cost = statistics.mean(costs) if costs else 0.0

    # Latency percentiles
    sorted_latencies = sorted(latencies)
    p50_latency = int(statistics.median(sorted_latencies)) if sorted_latencies else 0
    p95_idx = int(len(sorted_latencies) * 0.95)
    p95_latency = (
        sorted_latencies[min(p95_idx, len(sorted_latencies) - 1)] if sorted_latencies else 0
    )

    # Hallucination rate
    hallucination_rate = (
        sum(hallucination_flags) / len(hallucination_flags) if hallucination_flags else 0.0
    )

    # Average citation coverage
    avg_citation_coverage = statistics.mean(coverage_scores) if coverage_scores else 0.0

    return EvaluationMetrics(
        faithfulness=avg_faithfulness,
        answer_relevance=avg_relevance,
        retrieval_precision_at_k=avg_precision,
        retrieval_recall=avg_recall,
        avg_cost_usd=avg_cost,
        p50_latency_ms=p50_latency,
        p95_latency_ms=p95_latency,
        hallucination_rate=hallucination_rate,
        citation_coverage=avg_citation_coverage,
    )


def calculate_retrieval_precision(
    retrieved_ids: List[str], relevant_ids: List[str], k: int = 5
) -> float:
    """Calculate precision@k for retrieval.

    Args:
        retrieved_ids: List of retrieved chunk IDs
        relevant_ids: Set of relevant chunk IDs
        k: Number of top results to consider

    Returns:
        Precision score between 0.0 and 1.0
    """
    if not retrieved_ids or not relevant_ids:
        return 0.0

    top_k = retrieved_ids[:k]
    relevant_retrieved = sum(1 for rid in top_k if rid in relevant_ids)

    return relevant_retrieved / len(top_k)


def calculate_retrieval_recall(retrieved_ids: List[str], relevant_ids: List[str]) -> float:
    """Calculate recall for retrieval.

    Args:
        retrieved_ids: List of retrieved chunk IDs
        relevant_ids: List of relevant chunk IDs

    Returns:
        Recall score between 0.0 and 1.0
    """
    if not retrieved_ids or not relevant_ids:
        return 0.0

    relevant_set = set(relevant_ids)
    retrieved_set = set(retrieved_ids)

    relevant_retrieved = len(relevant_set & retrieved_set)

    return relevant_retrieved / len(relevant_set)


def calculate_citation_coverage(answer: str, citations: List[Dict[str, Any]]) -> float:
    """Calculate citation coverage for an answer.

    Args:
        answer: The generated answer text
        citations: List of citations

    Returns:
        Coverage score between 0.0 and 1.0
    """
    if not answer:
        return 1.0

    # Split answer into sentences
    import re

    sentences = re.split(r"[.!?]+", answer)
    sentences = [s.strip() for s in sentences if s.strip()]

    if not sentences:
        return 1.0

    # Count sentences with citations
    citation_pattern = r"\[\w{8}-\w{4}-\w{4}-\w{4}-\w{12}\]"
    cited_sentences = sum(1 for s in sentences if re.search(citation_pattern, s))

    # Estimate: each sentence should ideally have a citation
    return min(1.0, cited_sentences / len(sentences))
