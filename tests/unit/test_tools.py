"""Unit tests for tools."""

import asyncio
import sys

import pytest

# Import ToolRegistry directly to avoid issues with other modules
from src.core.tool_registry import ToolRegistry
from src.models.schemas import ToolInput, ToolOutput
from src.tools.base import BaseTool
from src.tools.calculator import CalculatorTool, SafeMathEvaluator
from src.tools.code_interpreter import CodeInterpreterTool
from src.tools.web_search import WebSearchTool


class TestSafeMathEvaluator:
    """Test SafeMathEvaluator class."""

    def test_simple_addition(self):
        """Test simple addition."""
        evaluator = SafeMathEvaluator()
        tree = __import__("ast").parse("2 + 3", mode="eval")
        result = evaluator.visit(tree)
        assert result == 5

    def test_complex_expression(self):
        """Test complex expression."""
        evaluator = SafeMathEvaluator()
        tree = __import__("ast").parse("15 * 23 + 7", mode="eval")
        result = evaluator.visit(tree)
        assert result == 352

    def test_power_operator(self):
        """Test power operator."""
        evaluator = SafeMathEvaluator()
        tree = __import__("ast").parse("2 ** 10", mode="eval")
        result = evaluator.visit(tree)
        assert result == 1024

    def test_floor_division(self):
        """Test floor division."""
        evaluator = SafeMathEvaluator()
        tree = __import__("ast").parse("17 // 5", mode="eval")
        result = evaluator.visit(tree)
        assert result == 3

    def test_modulo(self):
        """Test modulo operator."""
        evaluator = SafeMathEvaluator()
        tree = __import__("ast").parse("17 % 5", mode="eval")
        result = evaluator.visit(tree)
        assert result == 2

    def test_functions(self):
        """Test allowed functions."""
        evaluator = SafeMathEvaluator()
        tree = __import__("ast").parse("abs(-5) + max(1, 2, 3)", mode="eval")
        result = evaluator.visit(tree)
        assert result == 8

    def test_unary_operators(self):
        """Test unary operators."""
        evaluator = SafeMathEvaluator()
        tree = __import__("ast").parse("-5 + +3", mode="eval")
        result = evaluator.visit(tree)
        assert result == -2

    def test_decimal_numbers(self):
        """Test decimal numbers."""
        evaluator = SafeMathEvaluator()
        tree = __import__("ast").parse("3.14 * 2", mode="eval")
        result = evaluator.visit(tree)
        assert abs(result - 6.28) < 0.001

    def test_unsupported_operator_raises_error(self):
        """Test that unsupported operators raise errors."""
        evaluator = SafeMathEvaluator()
        tree = __import__("ast").parse("1 << 2", mode="eval")
        with pytest.raises(ValueError, match="Unsupported binary operator"):
            evaluator.visit(tree)

    def test_unknown_function_raises_error(self):
        """Test that unknown functions raise errors."""
        evaluator = SafeMathEvaluator()
        tree = __import__("ast").parse("eval('1+1')", mode="eval")
        with pytest.raises(ValueError, match="Unknown"):
            evaluator.visit(tree)


class TestCalculatorTool:
    """Test CalculatorTool class."""

    @pytest.fixture
    def calculator(self):
        """Create a calculator tool instance."""
        return CalculatorTool()

    @pytest.mark.asyncio
    async def test_simple_calculation(self, calculator):
        """Test simple calculation."""
        input_data = ToolInput(tool_name="calculator", parameters={"expression": "15 * 23 + 7"})
        result = await calculator.execute(input_data)

        assert result.success is True
        assert result.result == 352
        assert result.error is None
        assert result.tool_name == "calculator"
        assert result.latency_ms >= 0

    @pytest.mark.asyncio
    async def test_complex_expression(self, calculator):
        """Test complex expression."""
        input_data = ToolInput(
            tool_name="calculator", parameters={"expression": "(10 + 5) * 2 - 3"}
        )
        result = await calculator.execute(input_data)

        assert result.success is True
        assert result.result == 27

    @pytest.mark.asyncio
    async def test_functions(self, calculator):
        """Test mathematical functions."""
        input_data = ToolInput(
            tool_name="calculator", parameters={"expression": "abs(-10) + max(1, 5, 3)"}
        )
        result = await calculator.execute(input_data)

        assert result.success is True
        assert result.result == 15

    @pytest.mark.asyncio
    async def test_missing_expression(self, calculator):
        """Test missing expression parameter."""
        input_data = ToolInput(tool_name="calculator", parameters={})
        result = await calculator.execute(input_data)

        assert result.success is False
        assert result.error is not None
        assert "No expression provided" in result.error

    @pytest.mark.asyncio
    async def test_division_by_zero(self, calculator):
        """Test division by zero handling."""
        input_data = ToolInput(tool_name="calculator", parameters={"expression": "10 / 0"})
        result = await calculator.execute(input_data)

        assert result.success is False
        assert "Division by zero" in result.error

    @pytest.mark.asyncio
    async def test_invalid_syntax(self, calculator):
        """Test invalid syntax handling."""
        input_data = ToolInput(tool_name="calculator", parameters={"expression": "10 + * 5"})
        result = await calculator.execute(input_data)

        assert result.success is False
        assert "Invalid expression syntax" in result.error

    @pytest.mark.asyncio
    async def test_unsafe_expression(self, calculator):
        """Test that unsafe expressions are rejected."""
        input_data = ToolInput(
            tool_name="calculator",
            parameters={"expression": "__import__('os').system('ls')"},
        )
        result = await calculator.execute(input_data)

        assert result.success is False
        assert result.error is not None

    def test_tool_properties(self, calculator):
        """Test tool properties."""
        assert calculator.name == "calculator"
        assert "mathematical" in calculator.description.lower()

    def test_tool_schema(self, calculator):
        """Test tool schema."""
        schema = calculator.get_schema()
        assert schema["name"] == "calculator"
        assert "description" in schema
        assert "parameters" in schema
        assert "expression" in schema["parameters"]["properties"]


class TestWebSearchTool:
    """Test WebSearchTool class."""

    @pytest.fixture
    def web_search(self):
        """Create a web search tool instance."""
        return WebSearchTool()

    @pytest.mark.asyncio
    async def test_stub_returns_not_implemented(self, web_search):
        """Test that web search returns not implemented."""
        input_data = ToolInput(tool_name="web_search", parameters={"query": "test"})
        result = await web_search.execute(input_data)

        assert result.success is False
        assert "not implemented" in result.error.lower()
        assert result.result is None

    def test_tool_properties(self, web_search):
        """Test tool properties."""
        assert web_search.name == "web_search"
        assert "search" in web_search.description.lower()


class TestCodeInterpreterTool:
    """Test CodeInterpreterTool class."""

    @pytest.fixture
    def code_interpreter(self):
        """Create a code interpreter tool instance."""
        return CodeInterpreterTool()

    @pytest.mark.asyncio
    async def test_stub_returns_not_implemented(self, code_interpreter):
        """Test that code interpreter returns not implemented."""
        input_data = ToolInput(tool_name="code_interpreter", parameters={"code": "print('hello')"})
        result = await code_interpreter.execute(input_data)

        assert result.success is False
        assert "not fully implemented" in result.error.lower()
        assert result.result is None

    def test_tool_properties(self, code_interpreter):
        """Test tool properties."""
        assert code_interpreter.name == "code_interpreter"
        assert "python" in code_interpreter.description.lower()


class TestToolRegistry:
    """Test ToolRegistry class."""

    @pytest.fixture
    def registry(self):
        """Create a fresh tool registry."""
        return ToolRegistry()

    @pytest.fixture
    def calculator_tool(self):
        """Create a calculator tool."""
        return CalculatorTool()

    def test_register_tool(self, registry, calculator_tool):
        """Test registering a tool."""
        registry.register(calculator_tool)
        assert "calculator" in registry

    def test_register_duplicate_raises_error(self, registry, calculator_tool):
        """Test that registering duplicate tool raises error."""
        registry.register(calculator_tool)
        with pytest.raises(ValueError, match="already registered"):
            registry.register(calculator_tool)

    def test_get_tool(self, registry, calculator_tool):
        """Test getting a tool by name."""
        registry.register(calculator_tool)
        tool = registry.get("calculator")
        assert tool is not None
        assert tool.name == "calculator"

    def test_get_nonexistent_tool(self, registry):
        """Test getting a non-existent tool."""
        tool = registry.get("nonexistent")
        assert tool is None

    def test_unregister_tool(self, registry, calculator_tool):
        """Test unregistering a tool."""
        registry.register(calculator_tool)
        assert registry.unregister("calculator") is True
        assert "calculator" not in registry

    def test_unregister_nonexistent_tool(self, registry):
        """Test unregistering a non-existent tool."""
        assert registry.unregister("nonexistent") is False

    def test_list_tools(self, registry, calculator_tool):
        """Test listing all tools."""
        registry.register(calculator_tool)
        registry.register(WebSearchTool())

        tools = registry.list_tools()
        assert len(tools) == 2
        tool_names = [t["name"] for t in tools]
        assert "calculator" in tool_names
        assert "web_search" in tool_names

    def test_get_tool_schemas(self, registry, calculator_tool):
        """Test getting tool schemas."""
        registry.register(calculator_tool)
        schemas = registry.get_tool_schemas()
        assert len(schemas) == 1
        assert schemas[0]["name"] == "calculator"

    def test_get_all_tools(self, registry, calculator_tool):
        """Test getting all tools."""
        registry.register(calculator_tool)
        tools = registry.get_all_tools()
        assert len(tools) == 1
        assert "calculator" in tools

    def test_clear_registry(self, registry, calculator_tool):
        """Test clearing the registry."""
        registry.register(calculator_tool)
        assert len(registry) == 1
        registry.clear()
        assert len(registry) == 0

    def test_len_registry(self, registry, calculator_tool):
        """Test registry length."""
        assert len(registry) == 0
        registry.register(calculator_tool)
        assert len(registry) == 1

    @pytest.mark.asyncio
    async def test_execute_tool(self, registry, calculator_tool):
        """Test executing a tool through the registry."""
        registry.register(calculator_tool)
        result = await registry.execute_tool("calculator", {"expression": "2 + 2"})

        assert result.success is True
        assert result.result == 4

    @pytest.mark.asyncio
    async def test_execute_nonexistent_tool(self, registry):
        """Test executing a non-existent tool."""
        result = await registry.execute_tool("nonexistent", {"param": "value"})

        assert result.success is False
        assert "not found" in result.error.lower()
