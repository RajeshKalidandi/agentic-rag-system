"""Web search tool stub implementation."""

import time
from typing import Dict

from src.models.schemas import ToolInput, ToolOutput
from src.tools.base import BaseTool


class WebSearchTool(BaseTool):
    """Web search tool (stub implementation)."""

    @property
    def name(self) -> str:
        return "web_search"

    @property
    def description(self) -> str:
        return "Search the web for information (not yet implemented)"

    async def execute(self, input: ToolInput) -> ToolOutput:
        """Execute web search (stub - always returns not implemented)."""
        start_time = time.time()
        latency_ms = int((time.time() - start_time) * 1000)

        return ToolOutput(
            tool_name=self.name,
            success=False,
            result=None,
            error="Web search not implemented. Please use another tool.",
            latency_ms=latency_ms,
        )

    def get_schema(self) -> Dict:
        """Return the tool schema."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query",
                    }
                },
                "required": ["query"],
            },
        }
