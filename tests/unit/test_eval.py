"""Tests for evaluation module."""

from datetime import datetime
from unittest.mock import AsyncMock, Mock, patch

import pytest

from src.eval.judge import LLMJudge
from src.eval.metrics import (
    calculate_citation_coverage,
    calculate_metrics,
    calculate_retrieval_precision,
    calculate_retrieval_recall,
)
from src.models.schemas import EvaluationMetrics


class TestLLMJudge:
    """Tests for LLMJudge."""

    @pytest.fixture
    def judge(self):
        return LLMJudge()

    @pytest.mark.asyncio
    async def test_evaluate_faithfulness_high(self, judge):
        """Test faithfulness evaluation with high score."""
        mock_response = Mock()
        mock_response.choices = [
            Mock(message=Mock(content='{"faithfulness_score": 0.95, "reason": "Fully supported"}'))
        ]

        with patch.object(
            judge.client.chat.completions, "create", new_callable=AsyncMock
        ) as mock_create:
            mock_create.return_value = mock_response

            score = await judge.evaluate_faithfulness(
                "Paris is the capital of France", "Paris is the capital city of France."
            )

            assert score == 0.95
            mock_create.assert_called_once()

    @pytest.mark.asyncio
    async def test_evaluate_faithfulness_error(self, judge):
        """Test faithfulness evaluation with API error."""
        with patch.object(
            judge.client.chat.completions, "create", new_callable=AsyncMock
        ) as mock_create:
            mock_create.side_effect = Exception("API Error")

            score = await judge.evaluate_faithfulness("answer", "context")

            assert score == 0.0  # Returns conservative score on error

    @pytest.mark.asyncio
    async def test_evaluate_relevance_high(self, judge):
        """Test relevance evaluation with high score."""
        mock_response = Mock()
        mock_response.choices = [
            Mock(message=Mock(content='{"relevance_score": 0.9, "reason": "Same meaning"}'))
        ]

        with patch.object(
            judge.client.chat.completions, "create", new_callable=AsyncMock
        ) as mock_create:
            mock_create.return_value = mock_response

            score = await judge.evaluate_relevance(
                "Paris is the capital of France", "The capital of France is Paris"
            )

            assert score == 0.9

    @pytest.mark.asyncio
    async def test_check_hallucination_true(self, judge):
        """Test hallucination detection when hallucination exists."""
        mock_response = Mock()
        mock_response.choices = [
            Mock(
                message=Mock(
                    content='{"has_hallucination": true, "confidence": 0.8, "reason": "Not in context"}'
                )
            )
        ]

        with patch.object(
            judge.client.chat.completions, "create", new_callable=AsyncMock
        ) as mock_create:
            mock_create.return_value = mock_response

            has_hallucination, confidence = await judge.check_hallucination(
                "Paris has 10 million people", "Paris is the capital of France"
            )

            assert has_hallucination is True
            assert confidence == 0.8


class TestMetrics:
    """Tests for metrics calculation."""

    def test_calculate_metrics_empty(self):
        """Test metrics calculation with empty results."""
        metrics = calculate_metrics([])

        assert metrics.faithfulness == 0.0
        assert metrics.answer_relevance == 0.0
        assert metrics.avg_cost_usd == 0.0

    def test_calculate_metrics_single(self):
        """Test metrics calculation with single result."""
        results = [
            {
                "faithfulness": 0.9,
                "relevance": 0.85,
                "retrieval_precision": 0.8,
                "retrieval_recall": 0.75,
                "cost_usd": 0.05,
                "latency_ms": 1500,
                "has_hallucination": False,
                "citation_coverage": 0.95,
            }
        ]

        metrics = calculate_metrics(results)

        assert metrics.faithfulness == 0.9
        assert metrics.answer_relevance == 0.85
        assert metrics.retrieval_precision_at_k == 0.8
        assert metrics.retrieval_recall == 0.75
        assert metrics.avg_cost_usd == 0.05
        assert metrics.p50_latency_ms == 1500
        assert metrics.p95_latency_ms == 1500
        assert metrics.hallucination_rate == 0.0
        assert metrics.citation_coverage == 0.95

    def test_calculate_metrics_multiple(self):
        """Test metrics calculation with multiple results."""
        results = [
            {
                "faithfulness": 0.9,
                "relevance": 0.85,
                "retrieval_precision": 0.8,
                "retrieval_recall": 0.75,
                "cost_usd": 0.05,
                "latency_ms": 1000,
                "has_hallucination": False,
                "citation_coverage": 0.9,
            },
            {
                "faithfulness": 0.8,
                "relevance": 0.75,
                "retrieval_precision": 0.7,
                "retrieval_recall": 0.65,
                "cost_usd": 0.03,
                "latency_ms": 2000,
                "has_hallucination": True,
                "citation_coverage": 0.8,
            },
        ]

        metrics = calculate_metrics(results)

        assert pytest.approx(metrics.faithfulness, 0.01) == 0.85  # Average of 0.9 and 0.8
        assert pytest.approx(metrics.answer_relevance, 0.01) == 0.80  # Average of 0.85 and 0.75
        assert metrics.hallucination_rate == 0.5  # 1 out of 2 has hallucination
        assert metrics.p50_latency_ms == 1500  # Median

    def test_calculate_retrieval_precision(self):
        """Test precision@k calculation."""
        retrieved = ["id1", "id2", "id3", "id4", "id5"]
        relevant = ["id1", "id3", "id5", "id7"]

        precision = calculate_retrieval_precision(retrieved, relevant, k=3)

        # Top 3: id1 (relevant), id2 (not), id3 (relevant) -> 2/3
        assert pytest.approx(precision, 0.01) == 0.666

    def test_calculate_retrieval_precision_empty(self):
        """Test precision calculation with empty lists."""
        assert calculate_retrieval_precision([], ["id1"], k=5) == 0.0
        assert calculate_retrieval_precision(["id1"], [], k=5) == 0.0

    def test_calculate_retrieval_recall(self):
        """Test recall calculation."""
        retrieved = ["id1", "id2", "id3"]
        relevant = ["id1", "id3", "id5", "id7"]

        recall = calculate_retrieval_recall(retrieved, relevant)

        # Retrieved 2 relevant out of 4 total relevant
        assert recall == 0.5

    def test_calculate_retrieval_recall_empty(self):
        """Test recall calculation with empty lists."""
        assert calculate_retrieval_recall([], ["id1"]) == 0.0
        assert calculate_retrieval_recall(["id1"], []) == 0.0

    def test_calculate_citation_coverage(self):
        """Test citation coverage calculation."""
        answer = "Paris is the capital of France[12345678-1234-1234-1234-123456789abc]. It has 2 million people[87654321-4321-4321-4321-cba987654321]."
        citations = [
            {"chunk_id": "12345678-1234-1234-1234-123456789abc"},
            {"chunk_id": "87654321-4321-4321-4321-cba987654321"},
        ]

        coverage = calculate_citation_coverage(answer, citations)

        assert coverage > 0.0
        assert coverage <= 1.0

    def test_calculate_citation_coverage_empty(self):
        """Test citation coverage with empty answer."""
        assert calculate_citation_coverage("", []) == 1.0
        assert calculate_citation_coverage("Some answer without citations", []) < 1.0
