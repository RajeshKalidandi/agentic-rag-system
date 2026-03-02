"""Reflection engine for self-correction."""

import json
import re
from typing import List

import openai

from src.config import settings
from src.models.schemas import DocumentChunk, GeneratedAnswer, ReflectionResult


class ReflectionEngine:
    """Engine for reflecting on generated answers and determining if retry is needed."""

    def __init__(self):
        """Initialize the reflection engine with settings."""
        self.client = openai.AsyncOpenAI(
            api_key=settings.moonshot_api_key, base_url=settings.moonshot_base_url
        )
        self.max_retries = settings.max_reflection_retries
        self.faithfulness_threshold = settings.faithfulness_threshold
        self.citation_threshold = settings.citation_coverage_threshold

    async def reflect(
        self,
        query: str,
        answer: GeneratedAnswer,
        chunks: List[DocumentChunk],
        retry_count: int = 0,
    ) -> ReflectionResult:
        """
        Reflect on an answer to check quality and determine if retry is needed.

        Args:
            query: The original query
            answer: The generated answer
            chunks: The retrieved document chunks
            retry_count: Current retry attempt number

        Returns:
            ReflectionResult with scores and trigger decision
        """
        faithfulness_score = await self._check_faithfulness(answer, chunks)
        citation_coverage = self._check_citation_coverage(answer)
        confidence_score = answer.confidence

        issues = []

        if faithfulness_score < self.faithfulness_threshold:
            issues.append(
                f"Faithfulness score {faithfulness_score:.2f} below threshold "
                f"{self.faithfulness_threshold:.2f}"
            )

        if citation_coverage < self.citation_threshold:
            issues.append(
                f"Citation coverage {citation_coverage:.2f} below threshold "
                f"{self.citation_threshold:.2f}"
            )

        if confidence_score < 0.7:
            issues.append(f"Confidence score {confidence_score:.2f} below threshold 0.70")

        triggered = len(issues) > 0 and retry_count < self.max_retries

        return ReflectionResult(
            triggered=triggered,
            faithfulness_score=faithfulness_score,
            citation_coverage=citation_coverage,
            confidence_score=confidence_score,
            issues=issues,
            retry_count=retry_count,
        )

    async def _check_faithfulness(
        self, answer: GeneratedAnswer, chunks: List[DocumentChunk]
    ) -> float:
        """
        Use LLM-as-judge to evaluate if claims in answer are supported by context.

        Args:
            answer: The generated answer
            chunks: The retrieved document chunks

        Returns:
            Faithfulness score from 0.0 to 1.0
        """
        context = "\n\n".join([f"[{c.id}] {c.content}" for c in chunks])

        prompt = f"""
Evaluate if the following answer is fully supported by the context.
For each claim in the answer, check if it can be verified from the context.

Context:
{context}

Answer:
{answer.answer}

Rate the faithfulness from 0.0 to 1.0 where:
- 1.0 = All claims fully supported by context
- 0.5 = Some claims supported, some unsupported
- 0.0 = No claims supported or contradicts context

Respond in JSON:
{{
    "faithfulness_score": 0.0-1.0,
    "unsupported_claims": ["claim1", "claim2"],
    "reason": "explanation"
}}
"""

        response = await self.client.chat.completions.create(
            model=settings.fallback_llm,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
        )

        content = response.choices[0].message.content
        if content is None:
            return 0.0
        result = json.loads(content)
        return result.get("faithfulness_score", 0.0)

    def _check_citation_coverage(self, answer: GeneratedAnswer) -> float:
        """
        Check if all factual claims have citations.

        Uses a simple heuristic: counts citation markers and estimates
        coverage based on sentences with citations.

        Args:
            answer: The generated answer

        Returns:
            Citation coverage score from 0.0 to 1.0
        """
        sentences = re.split(r"[.!?]+", answer.answer)
        sentences = [s.strip() for s in sentences if s.strip()]

        citation_pattern = r"\[[\w\-]+\]"
        citations_found = len(re.findall(citation_pattern, answer.answer))

        if not sentences:
            return 1.0

        expected_citations = max(1, len(sentences) * 0.5)
        coverage = citations_found / expected_citations

        return min(1.0, coverage)


class InsufficientEvidenceHandler:
    """Handler for creating standardized insufficient evidence responses."""

    @staticmethod
    def create_response(reason: str) -> dict:
        """
        Create a standardized insufficient evidence response.

        Args:
            reason: The reason why evidence is insufficient

        Returns:
            Dictionary with standardized insufficient evidence response format
        """
        return {
            "answer": "INSUFFICIENT EVIDENCE",
            "confidence": 0.0,
            "reason": reason,
            "suggested_queries": [],
        }
