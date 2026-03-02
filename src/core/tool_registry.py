"""Tool registry for managing available tools."""

from typing import Dict, List, Optional, Type

from src.models.schemas import ToolInput, ToolOutput
from src.tools.base import BaseTool


class ToolRegistry:
    """Registry for managing tool instances."""

    def __init__(self):
        """Initialize an empty tool registry."""
        self._tools: Dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        """Register a tool in the registry.

        Args:
            tool: An instance of a tool implementing BaseTool

        Raises:
            ValueError: If a tool with the same name is already registered
        """
        if tool.name in self._tools:
            raise ValueError(f"Tool '{tool.name}' is already registered")
        self._tools[tool.name] = tool

    def unregister(self, tool_name: str) -> bool:
        """Remove a tool from the registry.

        Args:
            tool_name: Name of the tool to remove

        Returns:
            True if tool was found and removed, False otherwise
        """
        if tool_name in self._tools:
            del self._tools[tool_name]
            return True
        return False

    def get(self, name: str) -> Optional[BaseTool]:
        """Get a tool by name.

        Args:
            name: Name of the tool

        Returns:
            The tool instance if found, None otherwise
        """
        return self._tools.get(name)

    def list_tools(self) -> List[Dict[str, str]]:
        """List all registered tools with their schemas.

        Returns:
            List of dictionaries containing tool name and description
        """
        return [
            {"name": tool.name, "description": tool.description} for tool in self._tools.values()
        ]

    def get_tool_schemas(self) -> List[Dict]:
        """Get schemas for all registered tools.

        Returns:
            List of tool schemas for LLM function calling
        """
        return [tool.get_schema() for tool in self._tools.values()]

    def get_all_tools(self) -> Dict[str, BaseTool]:
        """Get all registered tools.

        Returns:
            Dictionary mapping tool names to tool instances
        """
        return self._tools.copy()

    def clear(self) -> None:
        """Clear all tools from the registry."""
        self._tools.clear()

    def __contains__(self, tool_name: str) -> bool:
        """Check if a tool is registered.

        Args:
            tool_name: Name of the tool to check

        Returns:
            True if tool is registered, False otherwise
        """
        return tool_name in self._tools

    def __len__(self) -> int:
        """Return the number of registered tools."""
        return len(self._tools)

    async def execute_tool(self, tool_name: str, parameters: Dict) -> ToolOutput:
        """Execute a tool by name with given parameters.

        Args:
            tool_name: Name of the tool to execute
            parameters: Parameters to pass to the tool

        Returns:
            ToolOutput from the tool execution

        Raises:
            ValueError: If tool is not found
        """
        tool = self.get(tool_name)
        if tool is None:
            return ToolOutput(
                tool_name=tool_name,
                success=False,
                result=None,
                error=f"Tool '{tool_name}' not found in registry",
                latency_ms=0,
            )

        tool_input = ToolInput(tool_name=tool_name, parameters=parameters)
        return await tool.execute(tool_input)
