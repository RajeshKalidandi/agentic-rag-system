"""Calculator tool for safe mathematical expression evaluation."""

import ast
import operator
import time
from typing import Any, Dict, Union

from src.models.schemas import ToolInput, ToolOutput
from src.tools.base import BaseTool


class SafeMathEvaluator(ast.NodeVisitor):
    """Safely evaluate mathematical expressions using AST."""

    # Supported binary operators
    BINARY_OPERATORS = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.Mod: operator.mod,
        ast.FloorDiv: operator.floordiv,
    }

    # Supported unary operators
    UNARY_OPERATORS = {
        ast.UAdd: operator.pos,
        ast.USub: operator.neg,
    }

    # Supported functions
    ALLOWED_FUNCTIONS = {
        "abs": abs,
        "round": round,
        "max": max,
        "min": min,
        "sum": sum,
        "pow": pow,
    }

    def __init__(self):
        self.names = {}

    def visit(self, node: ast.AST) -> Any:
        """Visit a node in the AST."""
        if isinstance(node, ast.Expression):
            return self.visit(node.body)
        elif isinstance(node, ast.BinOp):
            return self._eval_binop(node)
        elif isinstance(node, ast.UnaryOp):
            return self._eval_unaryop(node)
        elif isinstance(node, ast.Num):  # Python < 3.8
            return node.n
        elif isinstance(node, ast.Constant):  # Python >= 3.8
            if isinstance(node.value, (int, float)):
                return node.value
            raise ValueError(f"Unsupported constant type: {type(node.value)}")
        elif isinstance(node, ast.Call):
            return self._eval_call(node)
        elif isinstance(node, ast.Name):
            if node.id in self.ALLOWED_FUNCTIONS:
                return self.ALLOWED_FUNCTIONS[node.id]
            raise ValueError(f"Unknown name: {node.id}")
        elif isinstance(node, ast.Tuple):
            return tuple(self.visit(elt) for elt in node.elts)
        elif isinstance(node, ast.List):
            return [self.visit(elt) for elt in node.elts]
        else:
            raise ValueError(f"Unsupported node type: {type(node).__name__}")

    def _eval_binop(self, node: ast.BinOp) -> Union[int, float]:
        """Evaluate a binary operation."""
        op_type = type(node.op)
        if op_type not in self.BINARY_OPERATORS:
            raise ValueError(f"Unsupported binary operator: {op_type.__name__}")

        left = self.visit(node.left)
        right = self.visit(node.right)
        return self.BINARY_OPERATORS[op_type](left, right)

    def _eval_unaryop(self, node: ast.UnaryOp) -> Union[int, float]:
        """Evaluate a unary operation."""
        op_type = type(node.op)
        if op_type not in self.UNARY_OPERATORS:
            raise ValueError(f"Unsupported unary operator: {op_type.__name__}")

        operand = self.visit(node.operand)
        return self.UNARY_OPERATORS[op_type](operand)

    def _eval_call(self, node: ast.Call) -> Any:
        """Evaluate a function call."""
        if not isinstance(node.func, ast.Name):
            raise ValueError("Only simple function calls are supported")

        func_name = node.func.id
        if func_name not in self.ALLOWED_FUNCTIONS:
            raise ValueError(f"Unknown function: {func_name}")

        args = [self.visit(arg) for arg in node.args]
        kwargs = {kw.arg: self.visit(kw.value) for kw in node.keywords}

        return self.ALLOWED_FUNCTIONS[func_name](*args, **kwargs)


class CalculatorTool(BaseTool):
    """Tool for performing mathematical calculations safely."""

    @property
    def name(self) -> str:
        return "calculator"

    @property
    def description(self) -> str:
        return (
            "Perform mathematical calculations safely. "
            "Supports: +, -, *, /, ** (power), // (floor division), % (modulo). "
            "Functions: abs, round, max, min, sum, pow. "
            "Example: '15 * 23 + 7' or 'abs(-5) + 10'"
        )

    async def execute(self, input: ToolInput) -> ToolOutput:
        """Execute a mathematical expression safely.

        Args:
            input: ToolInput with parameters containing 'expression'

        Returns:
            ToolOutput with calculation result
        """
        start_time = time.time()

        try:
            expression = input.parameters.get("expression")
            if not expression:
                latency_ms = int((time.time() - start_time) * 1000)
                return ToolOutput(
                    tool_name=self.name,
                    success=False,
                    result=None,
                    error="No expression provided. Use 'expression' parameter.",
                    latency_ms=latency_ms,
                )

            # Clean the expression
            expression = str(expression).strip()

            # Parse and evaluate the expression safely
            try:
                tree = ast.parse(expression, mode="eval")
            except SyntaxError as e:
                latency_ms = int((time.time() - start_time) * 1000)
                return ToolOutput(
                    tool_name=self.name,
                    success=False,
                    result=None,
                    error=f"Invalid expression syntax: {str(e)}",
                    latency_ms=latency_ms,
                )

            evaluator = SafeMathEvaluator()
            result = evaluator.visit(tree)

            latency_ms = int((time.time() - start_time) * 1000)

            return ToolOutput(
                tool_name=self.name,
                success=True,
                result=result,
                error=None,
                latency_ms=latency_ms,
            )

        except ZeroDivisionError as e:
            latency_ms = int((time.time() - start_time) * 1000)
            return ToolOutput(
                tool_name=self.name,
                success=False,
                result=None,
                error=f"Division by zero: {str(e)}",
                latency_ms=latency_ms,
            )
        except Exception as e:
            latency_ms = int((time.time() - start_time) * 1000)
            return ToolOutput(
                tool_name=self.name,
                success=False,
                result=None,
                error=f"Calculation error: {str(e)}",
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
                    "expression": {
                        "type": "string",
                        "description": "Mathematical expression to evaluate",
                    }
                },
                "required": ["expression"],
            },
        }
