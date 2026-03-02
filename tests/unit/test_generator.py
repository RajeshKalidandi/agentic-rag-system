"""Tests for the answer generator."""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import openai
import pytest

from src.core.generator import AnswerGenerator
from src.models.schemas import Citation, DocumentChunk, GeneratedAnswer


@pytest.fixture
def sample_chunks():
    """Sample document chunks for testing."""
    return [
        DocumentChunk(
            id="uuid-1",
            content="Paris is the capital of France.",
            source="doc1",
        ),
        DocumentChunk(
            id="uuid-2",
            content="France is located in Europe.",
            source="doc1",
        ),
    ]


@pytest.fixture
def mock_openai_response():
    """Mock OpenAI API response."""
    response = MagicMock()
    response.choices = [
        MagicMock(
            message=MagicMock(
                content=json.dumps(
                    {
                        "answer": "Paris is the capital of France [uuid-1] and France is in Europe [uuid-2].",
                        "citations": [
                            {
                                "chunk_id": "uuid-1",
                                "text_snippet": "Paris is the capital of France.",
                                "claim": "Paris is the capital of France",
                            },
                            {
                                "chunk_id": "uuid-2",
                                "text_snippet": "France is located in Europe.",
                                "claim": "France is in Europe",
                            },
                        ],
                        "confidence": 0.95,
                    }
                )
            )
        )
    ]
    response.usage = MagicMock(prompt_tokens=100, completion_tokens=50)
    response.model = "gpt-4o"
    return response


class TestAnswerGenerator:
    """Test suite for AnswerGenerator."""

    @pytest.mark.asyncio
    async def test_generate_success(self, sample_chunks, mock_openai_response):
        """Test successful answer generation."""
        # Create mock client
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(return_value=mock_openai_response)

        # Create generator with mock client
        generator = AnswerGenerator(llm_client=mock_client)

        # Generate answer
        result = await generator.generate(
            query="What is the capital of France?",
            chunks=sample_chunks,
        )

        # Assertions
        assert isinstance(result, GeneratedAnswer)
        assert "Paris" in result.answer
        assert result.confidence == 0.95
        assert result.model_used == "gpt-4o"
        assert result.token_usage == {"input": 100, "output": 50}
        assert len(result.citations) == 2
        assert result.citations[0].chunk_id == "uuid-1"

        # Verify prompt contains context
        call_args = mock_client.chat.completions.create.call_args
        messages = call_args.kwargs["messages"]
        assert "[uuid-1] Paris is the capital of France." in messages[0]["content"]
        assert "[uuid-2] France is located in Europe." in messages[0]["content"]

    @pytest.mark.asyncio
    async def test_generate_fallback_on_timeout(self, sample_chunks, mock_openai_response):
        """Test fallback to smaller model on primary failure."""
        # Create mock client that fails on primary but succeeds on fallback
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(
            side_effect=[
                TimeoutError("Primary model timeout"),
                mock_openai_response,
            ]
        )

        generator = AnswerGenerator(llm_client=mock_client)

        # Generate answer - should fallback
        result = await generator.generate(
            query="What is the capital of France?",
            chunks=sample_chunks,
        )

        # Should have made 2 calls (primary failure + fallback success)
        assert mock_client.chat.completions.create.call_count == 2

        # Check that fallback model was used in second call
        calls = mock_client.chat.completions.create.call_args_list
        assert calls[0].kwargs["model"] == "gpt-4o"  # Primary
        assert calls[1].kwargs["model"] == "gpt-4o-mini"  # Fallback

    @pytest.mark.asyncio
    async def test_generate_fallback_on_error(self, sample_chunks, mock_openai_response):
        """Test fallback on generic error."""
        # Create mock client that raises exception on primary
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(
            side_effect=[
                Exception("Rate limit exceeded"),
                mock_openai_response,
            ]
        )

        generator = AnswerGenerator(llm_client=mock_client)

        # Generate answer - should fallback
        result = await generator.generate(
            query="What is the capital of France?",
            chunks=sample_chunks,
        )

        # Should have made 2 calls
        assert mock_client.chat.completions.create.call_count == 2
        assert "Paris" in result.answer

    @pytest.mark.asyncio
    async def test_generate_fallback_also_fails(self, sample_chunks):
        """Test that exception is raised when both primary and fallback fail."""
        # Create mock client that always fails
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(
            side_effect=TimeoutError("Both models timeout")
        )

        generator = AnswerGenerator(llm_client=mock_client)

        # Generate answer - should raise
        with pytest.raises(TimeoutError, match="Both models timeout"):
            await generator.generate(
                query="What is the capital of France?",
                chunks=sample_chunks,
            )

    @pytest.mark.asyncio
    async def test_generate_insufficient_evidence(self, sample_chunks):
        """Test handling of INSUFFICIENT EVIDENCE response."""
        # Create mock response with insufficient evidence
        response = MagicMock()
        response.choices = [
            MagicMock(
                message=MagicMock(
                    content=json.dumps(
                        {
                            "answer": "INSUFFICIENT EVIDENCE",
                            "citations": [],
                            "confidence": 0.0,
                        }
                    )
                )
            )
        ]
        response.usage = MagicMock(prompt_tokens=100, completion_tokens=20)
        response.model = "gpt-4o"

        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(return_value=response)

        generator = AnswerGenerator(llm_client=mock_client)

        result = await generator.generate(
            query="What is the population of Mars?",
            chunks=sample_chunks,
        )

        assert result.answer == "INSUFFICIENT EVIDENCE"
        assert result.confidence == 0.0
        assert len(result.citations) == 0

    @pytest.mark.asyncio
    async def test_generate_handles_invalid_citations(self, sample_chunks):
        """Test handling of invalid citation formats in response."""
        response = MagicMock()
        response.choices = [
            MagicMock(
                message=MagicMock(
                    content=json.dumps(
                        {
                            "answer": "Paris is the capital of France.",
                            "citations": [
                                {
                                    "chunk_id": "uuid-1",
                                    "text_snippet": "Paris is the capital of France.",
                                    "claim": "Paris is the capital of France",
                                },
                                {
                                    # Invalid citation - missing required fields
                                    "chunk_id": "uuid-2",
                                },
                            ],
                            "confidence": 0.8,
                        }
                    )
                )
            )
        ]
        response.usage = MagicMock(prompt_tokens=100, completion_tokens=30)
        response.model = "gpt-4o"

        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(return_value=response)

        generator = AnswerGenerator(llm_client=mock_client)

        # Should not raise, but will log warning for invalid citation
        result = await generator.generate(
            query="What is the capital of France?",
            chunks=sample_chunks,
        )

        # Should have at least the valid citation
        assert len(result.citations) >= 1
        assert result.citations[0].chunk_id == "uuid-1"


class TestCitationValidation:
    """Test citation validation functionality."""

    @pytest.mark.asyncio
    async def test_validate_citations_all_valid(self, sample_chunks, mock_openai_response):
        """Test validation when all citations are valid."""
        mock_client = AsyncMock()
        mock_client.chat.completions.create = AsyncMock(return_value=mock_openai_response)

        generator = AnswerGenerator(llm_client=mock_client)
        answer = await generator.generate("test query", sample_chunks)

        is_valid, issues = generator.validate_citations(answer, sample_chunks)

        assert is_valid is True
        assert len(issues) == 0

    @pytest.mark.asyncio
    async def test_validate_citations_invalid_chunk_id(self, sample_chunks):
        """Test validation when citation has invalid chunk_id."""
        answer = GeneratedAnswer(
            answer="Test answer with invalid citation [invalid-id].",
            citations=[
                Citation(
                    chunk_id="invalid-id",
                    text_snippet="some text",
                    claim="some claim",
                ),
            ],
            confidence=0.5,
            model_used="gpt-4o",
            token_usage={"input": 10, "output": 5},
        )

        generator = AnswerGenerator(llm_client=AsyncMock())
        is_valid, issues = generator.validate_citations(answer, sample_chunks)

        assert is_valid is False
        assert len(issues) == 1
        assert "invalid-id" in issues[0]

    @pytest.mark.asyncio
    async def test_validate_citations_mixed_valid_invalid(self, sample_chunks):
        """Test validation with mix of valid and invalid citations."""
        answer = GeneratedAnswer(
            answer="Test answer with mixed citations.",
            citations=[
                Citation(
                    chunk_id="uuid-1",
                    text_snippet="Paris is the capital of France.",
                    claim="Paris is the capital",
                ),
                Citation(
                    chunk_id="invalid-id",
                    text_snippet="some text",
                    claim="some claim",
                ),
            ],
            confidence=0.5,
            model_used="gpt-4o",
            token_usage={"input": 10, "output": 5},
        )

        generator = AnswerGenerator(llm_client=AsyncMock())
        is_valid, issues = generator.validate_citations(answer, sample_chunks)

        assert is_valid is False
        assert len(issues) == 1
        assert "invalid-id" in issues[0]

    @pytest.mark.asyncio
    async def test_validate_citations_empty(self, sample_chunks):
        """Test validation with no citations."""
        answer = GeneratedAnswer(
            answer="Test answer without citations.",
            citations=[],
            confidence=0.5,
            model_used="gpt-4o",
            token_usage={"input": 10, "output": 5},
        )

        generator = AnswerGenerator(llm_client=AsyncMock())
        is_valid, issues = generator.validate_citations(answer, sample_chunks)

        assert is_valid is True
        assert len(issues) == 0


class TestContextFormatting:
    """Test context formatting."""

    def test_format_context(self, sample_chunks):
        """Test context formatting for prompt."""
        generator = AnswerGenerator(llm_client=AsyncMock())
        context = generator._format_context(sample_chunks)

        assert "[uuid-1] Paris is the capital of France." in context
        assert "[uuid-2] France is located in Europe." in context
        assert "\n\n" in context

    def test_format_context_empty(self):
        """Test formatting empty chunks list."""
        generator = AnswerGenerator(llm_client=AsyncMock())
        context = generator._format_context([])

        assert context == ""

    def test_format_context_single_chunk(self, sample_chunks):
        """Test formatting single chunk."""
        generator = AnswerGenerator(llm_client=AsyncMock())
        context = generator._format_context([sample_chunks[0]])

        assert context == "[uuid-1] Paris is the capital of France."
