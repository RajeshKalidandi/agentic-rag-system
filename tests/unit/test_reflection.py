"""Tests for reflection engine."""

import json
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.core.reflection import InsufficientEvidenceHandler, ReflectionEngine
from src.models.schemas import Citation, DocumentChunk, GeneratedAnswer, ReflectionResult


@pytest.fixture
def mock_openai_client():
    """Create a mock OpenAI client."""
    mock = MagicMock()
    mock.chat = MagicMock()
    mock.chat.completions = MagicMock()
    return mock


@pytest.fixture
def reflection_settings():
    """Create mock settings."""
    mock = MagicMock()
    mock.max_reflection_retries = 2
    mock.faithfulness_threshold = 0.8
    mock.citation_coverage_threshold = 1.0
    mock.fallback_llm = "gpt-4o-mini"
    return mock


@pytest.fixture
def sample_chunks():
    """Create sample document chunks."""
    return [
        DocumentChunk(
            id="chunk-1",
            content="Paris is the capital of France.",
            source="france_guide.txt",
        ),
        DocumentChunk(
            id="chunk-2",
            content="France is in Western Europe.",
            source="europe_facts.txt",
        ),
    ]


@pytest.fixture
def sample_answer():
    """Create a sample generated answer."""
    return GeneratedAnswer(
        answer="The capital of France is Paris [chunk-1]. France is located in Western Europe [chunk-2].",
        citations=[
            Citation(
                chunk_id="chunk-1",
                text_snippet="Paris is the capital of France.",
                claim="Paris is the capital of France",
            ),
            Citation(
                chunk_id="chunk-2",
                text_snippet="France is in Western Europe.",
                claim="France is located in Western Europe",
            ),
        ],
        confidence=0.95,
        model_used="gpt-4o",
        token_usage={"input": 100, "output": 50},
    )


class TestInsufficientEvidenceHandler:
    """Tests for InsufficientEvidenceHandler."""

    def test_create_response_returns_dict(self):
        """Test that create_response returns a dict."""
        handler = InsufficientEvidenceHandler()
        response = handler.create_response("No sources found")

        assert isinstance(response, dict)
        assert response["answer"] == "INSUFFICIENT EVIDENCE"
        assert response["confidence"] == 0.0
        assert response["reason"] == "No sources found"
        assert isinstance(response["suggested_queries"], list)

    def test_create_response_with_custom_reason(self):
        """Test that custom reason is used."""
        handler = InsufficientEvidenceHandler()
        response = handler.create_response("Invalid query")

        assert response["reason"] == "Invalid query"

    def test_create_response_has_suggested_queries(self):
        """Test that suggested queries are included."""
        handler = InsufficientEvidenceHandler()
        response = handler.create_response("No sources")

        assert "suggested_queries" in response
        assert response["suggested_queries"] == []


class TestReflectionEngineInit:
    """Tests for ReflectionEngine initialization."""

    @patch("src.core.reflection.openai.AsyncOpenAI")
    @patch("src.core.reflection.settings")
    def test_init_with_settings(self, mock_settings, mock_openai_class):
        """Test that ReflectionEngine initializes with settings."""
        mock_openai = MagicMock()
        mock_openai_class.return_value = mock_openai

        engine = ReflectionEngine()

        assert engine.client == mock_openai
        assert engine.max_retries == mock_settings.max_reflection_retries
        assert engine.faithfulness_threshold == mock_settings.faithfulness_threshold
        assert engine.citation_threshold == mock_settings.citation_coverage_threshold


class TestCheckFaithfulness:
    """Tests for faithfulness checking."""

    @pytest.mark.asyncio
    @patch("src.core.reflection.openai.AsyncOpenAI")
    @patch("src.core.reflection.settings")
    async def test_check_faithfulness_high_score(
        self, mock_settings, mock_openai_class, sample_answer, sample_chunks
    ):
        """Test faithfulness check returns high score for supported claims."""
        mock_settings.fallback_llm = "gpt-4o-mini"

        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(
                message=MagicMock(
                    content=json.dumps(
                        {
                            "faithfulness_score": 0.95,
                            "unsupported_claims": [],
                            "reason": "All claims supported",
                        }
                    )
                )
            )
        ]
        mock_openai = MagicMock()
        mock_openai.chat.completions.create = AsyncMock(return_value=mock_response)
        mock_openai_class.return_value = mock_openai

        engine = ReflectionEngine()
        engine.client = mock_openai

        score = await engine._check_faithfulness(sample_answer, sample_chunks)

        assert score == 0.95
        mock_openai.chat.completions.create.assert_called_once()

    @pytest.mark.asyncio
    @patch("src.core.reflection.openai.AsyncOpenAI")
    @patch("src.core.reflection.settings")
    async def test_check_faithfulness_low_score(
        self, mock_settings, mock_openai_class, sample_chunks
    ):
        """Test faithfulness check returns low score for unsupported claims."""
        mock_settings.fallback_llm = "gpt-4o-mini"

        answer = GeneratedAnswer(
            answer="The capital of France is Berlin. Germany is in Asia.",
            citations=[],
            confidence=0.3,
            model_used="gpt-4o",
            token_usage={"input": 50, "output": 25},
        )

        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(
                message=MagicMock(
                    content=json.dumps(
                        {
                            "faithfulness_score": 0.2,
                            "unsupported_claims": [
                                "Berlin is capital of France",
                                "Germany is in Asia",
                            ],
                            "reason": "Multiple incorrect claims",
                        }
                    )
                )
            )
        ]
        mock_openai = MagicMock()
        mock_openai.chat.completions.create = AsyncMock(return_value=mock_response)
        mock_openai_class.return_value = mock_openai

        engine = ReflectionEngine()
        engine.client = mock_openai

        score = await engine._check_faithfulness(answer, sample_chunks)

        assert score == 0.2


class TestCheckCitationCoverage:
    """Tests for citation coverage checking."""

    @pytest.mark.asyncio
    @patch("src.core.reflection.openai.AsyncOpenAI")
    @patch("src.core.reflection.settings")
    async def test_full_citation_coverage(self, mock_settings, mock_openai_class):
        """Test full coverage when all sentences have citations."""
        mock_openai = MagicMock()
        mock_openai_class.return_value = mock_openai

        engine = ReflectionEngine()
        engine.client = mock_openai

        answer = GeneratedAnswer(
            answer="Paris is the capital [abc123def]. It is in France [xyz789abc].",
            citations=[],
            confidence=0.9,
            model_used="gpt-4o",
            token_usage={},
        )

        coverage = engine._check_citation_coverage(answer)

        assert coverage == 1.0

    @pytest.mark.asyncio
    @patch("src.core.reflection.openai.AsyncOpenAI")
    @patch("src.core.reflection.settings")
    async def test_partial_citation_coverage(self, mock_settings, mock_openai_class):
        """Test partial coverage with some citations."""
        mock_openai = MagicMock()
        mock_openai_class.return_value = mock_openai

        engine = ReflectionEngine()
        engine.client = mock_openai

        # 4 sentences, 1 citation -> expected 2 citations -> 1/2 = 0.5 coverage
        answer = GeneratedAnswer(
            answer="Paris is the capital [abc123def]. France is beautiful. It has great food. The wine is excellent.",
            citations=[],
            confidence=0.8,
            model_used="gpt-4o",
            token_usage={},
        )

        coverage = engine._check_citation_coverage(answer)

        assert coverage < 1.0
        assert coverage > 0.0
        assert coverage == 0.5

    @pytest.mark.asyncio
    @patch("src.core.reflection.openai.AsyncOpenAI")
    @patch("src.core.reflection.settings")
    async def test_zero_citation_coverage(self, mock_settings, mock_openai_class):
        """Test zero coverage with no citations."""
        mock_openai = MagicMock()
        mock_openai_class.return_value = mock_openai

        engine = ReflectionEngine()
        engine.client = mock_openai

        answer = GeneratedAnswer(
            answer="Paris is the capital. France is beautiful. It has great food.",
            citations=[],
            confidence=0.5,
            model_used="gpt-4o",
            token_usage={},
        )

        coverage = engine._check_citation_coverage(answer)

        assert coverage == 0.0

    @pytest.mark.asyncio
    @patch("src.core.reflection.openai.AsyncOpenAI")
    @patch("src.core.reflection.settings")
    async def test_citation_coverage_capped_at_1(self, mock_settings, mock_openai_class):
        """Test that coverage is capped at 1.0."""
        mock_openai = MagicMock()
        mock_openai_class.return_value = mock_openai

        engine = ReflectionEngine()
        engine.client = mock_openai

        answer = GeneratedAnswer(
            answer="Paris is great [a]. Food is good [b]. Wine is excellent [c].",
            citations=[],
            confidence=0.9,
            model_used="gpt-4o",
            token_usage={},
        )

        coverage = engine._check_citation_coverage(answer)

        assert coverage == 1.0


class TestReflectMethod:
    """Tests for the main reflect method."""

    @pytest.mark.asyncio
    @patch("src.core.reflection.openai.AsyncOpenAI")
    @patch("src.core.reflection.settings")
    async def test_reflect_passes_all_checks(
        self, mock_settings, mock_openai_class, sample_answer, sample_chunks
    ):
        """Test that reflection passes with good answer."""
        mock_settings.faithfulness_threshold = 0.8
        mock_settings.citation_coverage_threshold = 1.0
        mock_settings.max_reflection_retries = 2

        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(
                message=MagicMock(
                    content=json.dumps(
                        {
                            "faithfulness_score": 0.95,
                            "unsupported_claims": [],
                            "reason": "All supported",
                        }
                    )
                )
            )
        ]
        mock_openai = MagicMock()
        mock_openai.chat.completions.create = AsyncMock(return_value=mock_response)
        mock_openai_class.return_value = mock_openai

        engine = ReflectionEngine()
        engine.max_retries = 2
        engine.faithfulness_threshold = 0.8
        engine.citation_threshold = 1.0
        engine.client = mock_openai

        result = await engine.reflect("What is Paris?", sample_answer, sample_chunks)

        assert isinstance(result, ReflectionResult)
        assert result.triggered == False
        assert result.faithfulness_score == 0.95
        assert result.citation_coverage == 1.0
        assert result.confidence_score == 0.95
        assert len(result.issues) == 0
        assert result.retry_count == 0

    @pytest.mark.asyncio
    @patch("src.core.reflection.openai.AsyncOpenAI")
    @patch("src.core.reflection.settings")
    async def test_reflect_fails_faithfulness(
        self, mock_settings, mock_openai_class, sample_answer, sample_chunks
    ):
        """Test reflection triggers due to low faithfulness."""
        mock_settings.faithfulness_threshold = 0.8
        mock_settings.citation_coverage_threshold = 1.0
        mock_settings.max_reflection_retries = 2

        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(
                message=MagicMock(
                    content=json.dumps(
                        {
                            "faithfulness_score": 0.5,
                            "unsupported_claims": ["Claim 1"],
                            "reason": "Not fully supported",
                        }
                    )
                )
            )
        ]
        mock_openai = MagicMock()
        mock_openai.chat.completions.create = AsyncMock(return_value=mock_response)
        mock_openai_class.return_value = mock_openai

        engine = ReflectionEngine()
        engine.client = mock_openai

        result = await engine.reflect("What is Paris?", sample_answer, sample_chunks)

        assert result.triggered == True
        assert result.faithfulness_score == 0.5
        assert len(result.issues) > 0
        assert "faithfulness" in result.issues[0].lower()

    @pytest.mark.asyncio
    @patch("src.core.reflection.openai.AsyncOpenAI")
    @patch("src.core.reflection.settings")
    async def test_reflect_fails_citation_coverage(
        self, mock_settings, mock_openai_class, sample_chunks
    ):
        """Test reflection triggers due to low citation coverage."""
        mock_settings.faithfulness_threshold = 0.8
        mock_settings.citation_coverage_threshold = 1.0
        mock_settings.max_reflection_retries = 2

        # 4 sentences, 1 citation -> expected 2 citations -> 1/2 = 0.5 coverage
        answer = GeneratedAnswer(
            answer="Paris is the capital [chunk-1]. France is beautiful. It has great food. The wine is excellent.",
            citations=[],
            confidence=0.9,
            model_used="gpt-4o",
            token_usage={},
        )

        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(
                message=MagicMock(
                    content=json.dumps(
                        {
                            "faithfulness_score": 0.9,
                            "unsupported_claims": [],
                            "reason": "All supported",
                        }
                    )
                )
            )
        ]
        mock_openai = MagicMock()
        mock_openai.chat.completions.create = AsyncMock(return_value=mock_response)
        mock_openai_class.return_value = mock_openai

        engine = ReflectionEngine()
        engine.client = mock_openai

        result = await engine.reflect("What is Paris?", answer, sample_chunks)

        assert result.triggered == True
        assert result.faithfulness_score == 0.9
        assert result.citation_coverage < 1.0
        assert any("citation" in issue.lower() for issue in result.issues)

    @pytest.mark.asyncio
    @patch("src.core.reflection.openai.AsyncOpenAI")
    @patch("src.core.reflection.settings")
    async def test_reflect_fails_confidence(self, mock_settings, mock_openai_class, sample_chunks):
        """Test reflection triggers due to low confidence."""
        mock_settings.faithfulness_threshold = 0.8
        mock_settings.citation_coverage_threshold = 1.0
        mock_settings.max_reflection_retries = 2

        answer = GeneratedAnswer(
            answer="Paris is the capital [chunk-1].",
            citations=[],
            confidence=0.5,
            model_used="gpt-4o",
            token_usage={},
        )

        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(
                message=MagicMock(
                    content=json.dumps(
                        {
                            "faithfulness_score": 0.9,
                            "unsupported_claims": [],
                            "reason": "All supported",
                        }
                    )
                )
            )
        ]
        mock_openai = MagicMock()
        mock_openai.chat.completions.create = AsyncMock(return_value=mock_response)
        mock_openai_class.return_value = mock_openai

        engine = ReflectionEngine()
        engine.client = mock_openai

        result = await engine.reflect("What is Paris?", answer, sample_chunks)

        assert result.triggered == True
        assert result.confidence_score == 0.5
        assert any("confidence" in issue.lower() for issue in result.issues)

    @pytest.mark.asyncio
    @patch("src.core.reflection.openai.AsyncOpenAI")
    @patch("src.core.reflection.settings")
    async def test_reflect_does_not_trigger_when_max_retries_reached(
        self, mock_settings, mock_openai_class, sample_answer, sample_chunks
    ):
        """Test that reflection does not trigger when max retries reached."""
        mock_settings.faithfulness_threshold = 0.8
        mock_settings.citation_coverage_threshold = 1.0
        mock_settings.max_reflection_retries = 2

        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(
                message=MagicMock(
                    content=json.dumps(
                        {
                            "faithfulness_score": 0.5,
                            "unsupported_claims": ["Claim 1"],
                            "reason": "Not supported",
                        }
                    )
                )
            )
        ]
        mock_openai = MagicMock()
        mock_openai.chat.completions.create = AsyncMock(return_value=mock_response)
        mock_openai_class.return_value = mock_openai

        engine = ReflectionEngine()
        engine.client = mock_openai

        result = await engine.reflect("What is Paris?", sample_answer, sample_chunks, retry_count=2)

        assert result.triggered == False
        assert result.retry_count == 2
        assert len(result.issues) > 0

    @pytest.mark.asyncio
    @patch("src.core.reflection.openai.AsyncOpenAI")
    @patch("src.core.reflection.settings")
    async def test_reflect_tracks_retry_count(
        self, mock_settings, mock_openai_class, sample_answer, sample_chunks
    ):
        """Test that retry_count is passed through correctly."""
        mock_settings.faithfulness_threshold = 0.8
        mock_settings.citation_coverage_threshold = 1.0
        mock_settings.max_reflection_retries = 2

        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(
                message=MagicMock(
                    content=json.dumps(
                        {
                            "faithfulness_score": 0.95,
                            "unsupported_claims": [],
                            "reason": "All supported",
                        }
                    )
                )
            )
        ]
        mock_openai = MagicMock()
        mock_openai.chat.completions.create = AsyncMock(return_value=mock_response)
        mock_openai_class.return_value = mock_openai

        engine = ReflectionEngine()
        engine.max_retries = 2
        engine.faithfulness_threshold = 0.8
        engine.citation_threshold = 1.0
        engine.client = mock_openai

        result = await engine.reflect("What is Paris?", sample_answer, sample_chunks, retry_count=1)

        assert result.retry_count == 1

    @pytest.mark.asyncio
    @patch("src.core.reflection.openai.AsyncOpenAI")
    @patch("src.core.reflection.settings")
    async def test_reflect_multiple_issues(self, mock_settings, mock_openai_class, sample_chunks):
        """Test that multiple issues are all reported."""
        mock_settings.faithfulness_threshold = 0.8
        mock_settings.citation_coverage_threshold = 1.0
        mock_settings.max_reflection_retries = 2

        answer = GeneratedAnswer(
            answer="Paris is the capital. France is beautiful.",
            citations=[],
            confidence=0.5,
            model_used="gpt-4o",
            token_usage={},
        )

        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(
                message=MagicMock(
                    content=json.dumps(
                        {
                            "faithfulness_score": 0.6,
                            "unsupported_claims": ["Claim 1"],
                            "reason": "Not fully supported",
                        }
                    )
                )
            )
        ]
        mock_openai = MagicMock()
        mock_openai.chat.completions.create = AsyncMock(return_value=mock_response)
        mock_openai_class.return_value = mock_openai

        engine = ReflectionEngine()
        engine.client = mock_openai

        result = await engine.reflect("What is Paris?", answer, sample_chunks)

        assert len(result.issues) >= 3
        assert any("faithfulness" in issue.lower() for issue in result.issues)
        assert any("citation" in issue.lower() for issue in result.issues)
        assert any("confidence" in issue.lower() for issue in result.issues)
