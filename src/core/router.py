"""Query router for classifying queries into appropriate handlers."""

import json
import time
from typing import Optional

import openai

from src.config import settings
from src.models.schemas import QueryRoute, RouterOutput


class QueryRouter:
    """Routes queries to appropriate handlers using LLM classification."""

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        """Initialize the query router.

        Args:
            api_key: Moonshot API key (defaults to settings.moonshot_api_key)
            model: Model to use for routing (defaults to settings.fallback_llm)
        """
        self.api_key = api_key or settings.moonshot_api_key
        self.model = model or settings.fallback_llm
        self.client = openai.AsyncOpenAI(api_key=self.api_key, base_url=settings.moonshot_base_url)

    async def route(self, query: str) -> RouterOutput:
        """Classify a query and return routing decision.

        Args:
            query: The user's query string

        Returns:
            RouterOutput with route, confidence, reason, and suggested tools
        """
        prompt = f"""Analyze the following query and classify it into one of these categories:

- RETRIEVAL: Factual queries requiring knowledge base lookup (e.g., "What is the capital of France?", "How does machine learning work?")
- TOOL_CALL: Queries requiring external tools like calculator, search, or code execution (e.g., "Calculate 15 * 23", "Search for recent news", "Run this Python code")
- DIRECT_GENERATION: Creative, opinion, or open-ended queries (e.g., "Write a poem about spring", "What do you think about AI?", "Explain a concept in my own words")
- MULTI_STEP: Complex queries requiring multiple steps or planning (e.g., "Compare Python and JavaScript for web development, then recommend which to learn first", "Find the best restaurants nearby and check their ratings")

Query: "{query}"

Respond in JSON format:
{{
    "route": "RETRIEVAL|TOOL_CALL|DIRECT_GENERATION|MULTI_STEP",
    "confidence": 0.0-1.0,
    "reason": "explanation of why this route was chosen",
    "suggested_tools": ["tool_name1", "tool_name2"]
}}

Guidelines:
- RETRIEVAL: Use when the answer likely exists in a knowledge base
- TOOL_CALL: Use for calculations, searches, code execution, or real-time data
- DIRECT_GENERATION: Use for creative tasks, opinions, or when no specific knowledge is needed
- MULTI_STEP: Use when the query requires multiple distinct operations or complex reasoning
- confidence: 0.9+ for clear cases, 0.6-0.8 for ambiguous cases, 0.5-0.6 for very unclear cases
- suggested_tools: List relevant tool names (e.g., "calculator", "web_search", "code_interpreter") or empty list
"""

        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
                temperature=0.1,  # Low temperature for consistent routing
                max_tokens=200,
            )

            content = response.choices[0].message.content
            result = json.loads(content)

            # Validate and normalize the result
            route_str = result.get("route", "RETRIEVAL").upper()
            try:
                route = QueryRoute(route_str)
            except ValueError:
                # Default to RETRIEVAL if invalid route
                route = QueryRoute.RETRIEVAL

            confidence = float(result.get("confidence", 0.5))
            # Clamp confidence to 0-1 range
            confidence = max(0.0, min(1.0, confidence))

            suggested_tools = result.get("suggested_tools", [])
            if not isinstance(suggested_tools, list):
                suggested_tools = []

            return RouterOutput(
                route=route,
                confidence=confidence,
                reason=result.get("reason", "No reason provided"),
                suggested_tools=suggested_tools,
            )

        except openai.APIError as e:
            # Handle API errors gracefully - default to RETRIEVAL
            return RouterOutput(
                route=QueryRoute.RETRIEVAL,
                confidence=0.5,
                reason=f"Error during routing: {str(e)}. Defaulting to RETRIEVAL.",
                suggested_tools=[],
            )
        except json.JSONDecodeError as e:
            # Handle JSON parsing errors
            return RouterOutput(
                route=QueryRoute.RETRIEVAL,
                confidence=0.5,
                reason=f"Error parsing routing response: {str(e)}. Defaulting to RETRIEVAL.",
                suggested_tools=[],
            )
        except Exception as e:
            # Handle any other errors
            return RouterOutput(
                route=QueryRoute.RETRIEVAL,
                confidence=0.5,
                reason=f"Unexpected error: {str(e)}. Defaulting to RETRIEVAL.",
                suggested_tools=[],
            )

    async def route_with_fallback(
        self, query: str, fallback_route: QueryRoute = QueryRoute.RETRIEVAL
    ) -> RouterOutput:
        """Route with explicit fallback option.

        Args:
            query: The user's query string
            fallback_route: Route to use if classification fails

        Returns:
            RouterOutput with routing decision
        """
        try:
            return await self.route(query)
        except Exception:
            return RouterOutput(
                route=fallback_route,
                confidence=0.5,
                reason=f"Routing failed, using fallback route: {fallback_route.value}",
                suggested_tools=[],
            )
