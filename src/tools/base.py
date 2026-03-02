"""Base tool interface for the Agentic RAG system."""

from abc import ABC, abstractmethod
from typing import Dict, List

from src.models.schemas import ToolInput, ToolOutput


class BaseTool(ABC):
    """Abstract base class for all tools."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the tool name."""
        pass

    @property
    @abstractmethod
    def description(self) -> str:
        """Return the tool description."""
        pass

    @abstractmethod
    async def execute(self, input: ToolInput) -> ToolOutput:
        """Execute the tool with given input.

        Args:
            input: ToolInput containing tool_name and parameters

        Returns:
            ToolOutput with result, success status, and latency
        """
        pass

    def get_schema(self) -> Dict:
        """Return the tool schema for LLM function calling.

        Returns:
            Dictionary with tool name, description
        """
        return {
            "name": self.name,
            "description": self.description,
        }
