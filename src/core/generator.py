"""LLM answer generation with citation enforcement."""

import json
from typing import List, Tuple

import openai
import structlog

from src.config import settings
from src.models.schemas import Citation, DocumentChunk, GeneratedAnswer

logger = structlog.get_logger()


class AnswerGenerator:
    """Generate answers from retrieved chunks with citation enforcement."""

    def __init__(self, llm_client: openai.AsyncOpenAI = None):
        """Initialize the answer generator.

        Args:
            llm_client: Optional LLM client instance for dependency injection
        """
        self.client = llm_client or openai.AsyncOpenAI(
            api_key=settings.moonshot_api_key, base_url=settings.moonshot_base_url
        )
        self.primary_model = settings.primary_llm
        self.fallback_model = settings.fallback_llm
        self.logger = logger.bind(component="AnswerGenerator")

    async def generate(
        self,
        query: str,
        chunks: List[DocumentChunk],
        timeout: int = 30,
    ) -> GeneratedAnswer:
        """Generate an answer using provided chunks with citations.

        Args:
            query: The user query
            chunks: List of document chunks to use as context
            timeout: Timeout in seconds for LLM call

        Returns:
            GeneratedAnswer with answer text, citations, and metadata
        """
        context = self._format_context(chunks)

        prompt = f"""Answer the following question using ONLY the provided context.
You MUST cite your sources using [chunk_id] format after each claim.
If you cannot answer from the context, say "INSUFFICIENT EVIDENCE".

Context:
{context}

Question: {query}

Respond in JSON format:
{{
    "answer": "your answer with [chunk_id] citations",
    "citations": [
        {{
            "chunk_id": "id",
            "text_snippet": "quoted text",
            "claim": "claim supported by snippet"
        }}
    ],
    "confidence": 0.0-1.0
}}"""

        try:
            self.logger.info("generating_answer", model=self.primary_model, query=query[:50])
            response = await self.client.chat.completions.create(
                model=self.primary_model,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
                timeout=timeout,
            )
            model_used = self.primary_model
        except Exception as e:
            self.logger.warning(
                "primary_model_failed",
                error=str(e),
                model=self.primary_model,
                fallback=self.fallback_model,
            )
            try:
                response = await self.client.chat.completions.create(
                    model=self.fallback_model,
                    messages=[{"role": "user", "content": prompt}],
                    response_format={"type": "json_object"},
                    timeout=timeout,
                )
                model_used = self.fallback_model
            except Exception as fallback_error:
                self.logger.error(
                    "fallback_model_failed",
                    error=str(fallback_error),
                    model=self.fallback_model,
                )
                raise fallback_error

        result = json.loads(response.choices[0].message.content)

        citations = []
        for c in result.get("citations", []):
            try:
                citations.append(Citation(**c))
            except Exception as e:
                self.logger.warning("invalid_citation_format", citation=c, error=str(e))

        token_usage = {
            "input": response.usage.prompt_tokens,
            "output": response.usage.completion_tokens,
        }

        self.logger.info(
            "answer_generated",
            model=model_used,
            confidence=result.get("confidence", 0.5),
            citations_count=len(citations),
            token_usage=token_usage,
        )

        return GeneratedAnswer(
            answer=result["answer"],
            citations=citations,
            confidence=result.get("confidence", 0.5),
            model_used=model_used,
            token_usage=token_usage,
        )

    def _format_context(self, chunks: List[DocumentChunk]) -> str:
        """Format chunks for the prompt.

        Args:
            chunks: List of document chunks

        Returns:
            Formatted context string
        """
        formatted = []
        for chunk in chunks:
            formatted.append(f"[{chunk.id}] {chunk.content}")
        return "\n\n".join(formatted)

    def validate_citations(
        self, answer: GeneratedAnswer, available_chunks: List[DocumentChunk]
    ) -> Tuple[bool, List[str]]:
        """Validate that all citations map to available chunks.

        Args:
            answer: The generated answer with citations
            available_chunks: List of chunks that were provided as context

        Returns:
            Tuple of (is_valid, list_of_issues)
        """
        available_ids = {c.id for c in available_chunks}
        issues = []

        for citation in answer.citations:
            if citation.chunk_id not in available_ids:
                issues.append(f"Invalid citation: {citation.chunk_id}")

        is_valid = len(issues) == 0

        if not is_valid:
            self.logger.warning(
                "citation_validation_failed",
                issues=issues,
                available_ids=list(available_ids)[:5],
            )

        return is_valid, issues
