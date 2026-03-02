"""LLM-as-judge for evaluating answer quality."""

import json
from typing import List, Optional

import openai

from src.config import settings


class LLMJudge:
    """Uses LLM to evaluate answer quality."""

    def __init__(self, model: str = "kimi-k2-5"):
        self.client = openai.AsyncOpenAI(
            api_key=settings.moonshot_api_key, base_url=settings.moonshot_base_url
        )
        self.model = model

    async def evaluate_faithfulness(self, answer: str, context: str) -> float:
        """Evaluate if answer is faithful to the provided context.

        Returns:
            Faithfulness score between 0.0 and 1.0
        """
        prompt = f"""
        Evaluate if the following answer is fully supported by the provided context.
        
        Context:
        {context}
        
        Answer:
        {answer}
        
        Rate the faithfulness from 0.0 to 1.0 where:
        - 1.0 = All claims fully supported by context
        - 0.5 = Some claims supported, some unsupported
        - 0.0 = No claims supported or contradicts context
        
        Respond in JSON format:
        {{
            "faithfulness_score": 0.0-1.0,
            "unsupported_claims": ["claim1", "claim2"],
            "reason": "explanation"
        }}
        """

        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
                temperature=0.0,
            )

            result = json.loads(response.choices[0].message.content)
            score = float(result.get("faithfulness_score", 0.0))
            return max(0.0, min(1.0, score))
        except Exception as e:
            # Return conservative score on error
            return 0.0

    async def evaluate_relevance(self, answer: str, expected: str) -> float:
        """Evaluate how relevant the answer is to the expected answer.

        Uses semantic similarity via LLM judgment.

        Returns:
            Relevance score between 0.0 and 1.0
        """
        prompt = f"""
        Compare the following two answers and rate their semantic similarity/relevance.
        
        Expected Answer:
        {expected}
        
        Generated Answer:
        {answer}
        
        Rate the relevance from 0.0 to 1.0 where:
        - 1.0 = Perfect match, same meaning
        - 0.8 = High relevance, covers same facts with minor differences
        - 0.5 = Partially relevant, some overlap
        - 0.0 = Completely different or irrelevant
        
        Respond in JSON format:
        {{
            "relevance_score": 0.0-1.0,
            "reason": "explanation of rating"
        }}
        """

        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
                temperature=0.0,
            )

            result = json.loads(response.choices[0].message.content)
            score = float(result.get("relevance_score", 0.0))
            return max(0.0, min(1.0, score))
        except Exception as e:
            # Return conservative score on error
            return 0.0

    async def check_hallucination(
        self, answer: str, context: str, citations: Optional[List[dict]] = None
    ) -> tuple[bool, float]:
        """Check if answer contains hallucinations.

        Returns:
            Tuple of (has_hallucination, confidence_score)
        """
        prompt = f"""
        Check if the following answer contains any hallucinations (claims not supported by context).
        
        Context:
        {context}
        
        Answer:
        {answer}
        
        Respond in JSON format:
        {{
            "has_hallucination": true/false,
            "confidence": 0.0-1.0,
            "hallucinated_claims": ["claim1", "claim2"],
            "reason": "explanation"
        }}
        """

        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
                temperature=0.0,
            )

            result = json.loads(response.choices[0].message.content)
            has_hallucination = result.get("has_hallucination", False)
            confidence = float(result.get("confidence", 0.5))
            return has_hallucination, confidence
        except Exception as e:
            # Assume hallucination on error (conservative)
            return True, 0.5
