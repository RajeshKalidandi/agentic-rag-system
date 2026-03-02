"""Unit tests for query router."""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# Import router directly to avoid issues with other modules
from src.core.router import QueryRouter
from src.models.schemas import QueryRoute, RouterOutput


class TestQueryRouter:
    """Test QueryRouter class."""

    @pytest.fixture
    def mock_openai_response(self):
        """Create a mock OpenAI response."""
        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(
                message=MagicMock(
                    content=json.dumps(
                        {
                            "route": "RETRIEVAL",
                            "confidence": 0.95,
                            "reason": "Factual question requiring knowledge lookup",
                            "suggested_tools": [],
                        }
                    )
                )
            )
        ]
        return mock_response

    @pytest.mark.asyncio
    async def test_route_retrieval_query(self, mock_openai_response):
        """Test routing a factual query to RETRIEVAL."""
        with patch("openai.AsyncOpenAI") as mock_client_class:
            mock_client = MagicMock()
            mock_client.chat.completions.create = AsyncMock(return_value=mock_openai_response)
            mock_client_class.return_value = mock_client

            router = QueryRouter(api_key="test_key", model="gpt-4o-mini")
            result = await router.route("What is the capital of France?")

            assert isinstance(result, RouterOutput)
            assert result.route == QueryRoute.RETRIEVAL
            assert result.confidence == 0.95
            assert "Factual question" in result.reason

    @pytest.mark.asyncio
    async def test_route_tool_call_query(self):
        """Test routing a calculation query to TOOL_CALL."""
        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(
                message=MagicMock(
                    content=json.dumps(
                        {
                            "route": "TOOL_CALL",
                            "confidence": 0.98,
                            "reason": "Requires calculator tool",
                            "suggested_tools": ["calculator"],
                        }
                    )
                )
            )
        ]

        with patch("openai.AsyncOpenAI") as mock_client_class:
            mock_client = MagicMock()
            mock_client.chat.completions.create = AsyncMock(return_value=mock_response)
            mock_client_class.return_value = mock_client

            router = QueryRouter(api_key="test_key", model="gpt-4o-mini")
            result = await router.route("Calculate 15 * 23")

            assert result.route == QueryRoute.TOOL_CALL
            assert "calculator" in result.suggested_tools

    @pytest.mark.asyncio
    async def test_route_direct_generation_query(self):
        """Test routing a creative query to DIRECT_GENERATION."""
        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(
                message=MagicMock(
                    content=json.dumps(
                        {
                            "route": "DIRECT_GENERATION",
                            "confidence": 0.92,
                            "reason": "Creative writing task",
                            "suggested_tools": [],
                        }
                    )
                )
            )
        ]

        with patch("openai.AsyncOpenAI") as mock_client_class:
            mock_client = MagicMock()
            mock_client.chat.completions.create = AsyncMock(return_value=mock_response)
            mock_client_class.return_value = mock_client

            router = QueryRouter(api_key="test_key", model="gpt-4o-mini")
            result = await router.route("Write a poem about spring")

            assert result.route == QueryRoute.DIRECT_GENERATION

    @pytest.mark.asyncio
    async def test_route_multi_step_query(self):
        """Test routing a complex query to MULTI_STEP."""
        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(
                message=MagicMock(
                    content=json.dumps(
                        {
                            "route": "MULTI_STEP",
                            "confidence": 0.88,
                            "reason": "Complex comparison requiring multiple steps",
                            "suggested_tools": ["web_search"],
                        }
                    )
                )
            )
        ]

        with patch("openai.AsyncOpenAI") as mock_client_class:
            mock_client = MagicMock()
            mock_client.chat.completions.create = AsyncMock(return_value=mock_response)
            mock_client_class.return_value = mock_client

            router = QueryRouter(api_key="test_key", model="gpt-4o-mini")
            result = await router.route("Compare Python and JavaScript for web development")

            assert result.route == QueryRoute.MULTI_STEP
            assert "web_search" in result.suggested_tools

    @pytest.mark.asyncio
    async def test_route_handles_api_error(self):
        """Test that router handles API errors gracefully."""
        with patch("openai.AsyncOpenAI") as mock_client_class:
            mock_client = MagicMock()
            mock_client.chat.completions.create = AsyncMock(side_effect=Exception("API Error"))
            mock_client_class.return_value = mock_client

            router = QueryRouter(api_key="test_key", model="gpt-4o-mini")
            result = await router.route("What is AI?")

            # Should default to RETRIEVAL on error
            assert result.route == QueryRoute.RETRIEVAL
            assert result.confidence == 0.5
            assert "error" in result.reason.lower()

    @pytest.mark.asyncio
    async def test_route_handles_json_decode_error(self):
        """Test that router handles JSON decode errors gracefully."""
        mock_response = MagicMock()
        mock_response.choices = [MagicMock(message=MagicMock(content="Invalid JSON"))]

        with patch("openai.AsyncOpenAI") as mock_client_class:
            mock_client = MagicMock()
            mock_client.chat.completions.create = AsyncMock(return_value=mock_response)
            mock_client_class.return_value = mock_client

            router = QueryRouter(api_key="test_key", model="gpt-4o-mini")
            result = await router.route("What is AI?")

            # Should default to RETRIEVAL on error
            assert result.route == QueryRoute.RETRIEVAL
            assert result.confidence == 0.5

    @pytest.mark.asyncio
    async def test_route_clamps_confidence(self):
        """Test that confidence is clamped to 0-1 range."""
        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(
                message=MagicMock(
                    content=json.dumps(
                        {
                            "route": "RETRIEVAL",
                            "confidence": 1.5,  # Out of range
                            "reason": "Test",
                            "suggested_tools": [],
                        }
                    )
                )
            )
        ]

        with patch("openai.AsyncOpenAI") as mock_client_class:
            mock_client = MagicMock()
            mock_client.chat.completions.create = AsyncMock(return_value=mock_response)
            mock_client_class.return_value = mock_client

            router = QueryRouter(api_key="test_key", model="gpt-4o-mini")
            result = await router.route("Test query")

            assert result.confidence == 1.0  # Clamped to max

    @pytest.mark.asyncio
    async def test_route_invalid_route_defaults_to_retrieval(self):
        """Test that invalid route values default to RETRIEVAL."""
        mock_response = MagicMock()
        mock_response.choices = [
            MagicMock(
                message=MagicMock(
                    content=json.dumps(
                        {
                            "route": "INVALID_ROUTE",
                            "confidence": 0.9,
                            "reason": "Test",
                            "suggested_tools": [],
                        }
                    )
                )
            )
        ]

        with patch("openai.AsyncOpenAI") as mock_client_class:
            mock_client = MagicMock()
            mock_client.chat.completions.create = AsyncMock(return_value=mock_response)
            mock_client_class.return_value = mock_client

            router = QueryRouter(api_key="test_key", model="gpt-4o-mini")
            result = await router.route("Test query")

            assert result.route == QueryRoute.RETRIEVAL

    @pytest.mark.asyncio
    async def test_route_with_fallback(self):
        """Test route_with_fallback method."""
        with patch("openai.AsyncOpenAI") as mock_client_class:
            mock_client = MagicMock()
            # First call raises exception, second returns valid response
            mock_client.chat.completions.create = AsyncMock(
                side_effect=[
                    Exception("API Error"),
                    MagicMock(
                        choices=[
                            MagicMock(
                                message=MagicMock(
                                    content=json.dumps(
                                        {
                                            "route": "RETRIEVAL",
                                            "confidence": 0.8,
                                            "reason": "Test",
                                            "suggested_tools": [],
                                        }
                                    )
                                )
                            )
                        ]
                    ),
                ]
            )
            mock_client_class.return_value = mock_client

            router = QueryRouter(api_key="test_key", model="gpt-4o-mini")

            # First call - API error, returns RETRIEVAL (caught internally)
            result = await router.route("Test query")
            assert result.route == QueryRoute.RETRIEVAL
            assert result.confidence == 0.5  # Error confidence

            # Second call - normal operation
            result = await router.route("Test query")
            assert result.route == QueryRoute.RETRIEVAL
            assert result.confidence == 0.8
