"""API-specific schemas for the Agentic RAG system.

This module contains schemas that are specific to the API layer,
such as error responses and health check responses.
"""

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class HealthCheckResponse(BaseModel):
    """Response from the health check endpoint."""

    status: str = Field(..., description="Health status of the service")
    version: str = Field(..., description="API version")
    timestamp: str = Field(..., description="ISO timestamp of the health check")


class ErrorResponse(BaseModel):
    """Error response from the API."""

    error: str = Field(..., description="Error message")
    detail: Optional[str] = Field(None, description="Detailed error information")
    trace_id: Optional[str] = Field(None, description="Trace ID for debugging")


class QueryMetrics(BaseModel):
    """Metrics for a single query execution."""

    latency_ms: int = Field(..., description="Total query latency in milliseconds")
    cost_usd: float = Field(..., description="Estimated cost in USD")
    tokens_input: int = Field(0, description="Total input tokens used")
    tokens_output: int = Field(0, description="Total output tokens used")


class ComponentStatus(BaseModel):
    """Status of a system component."""

    name: str = Field(..., description="Component name")
    status: str = Field(..., description="Component status (healthy/degraded/unavailable)")
    latency_ms: Optional[int] = Field(None, description="Component latency if applicable")
    message: Optional[str] = Field(None, description="Status message")


class SystemStatusResponse(BaseModel):
    """Response from the system status endpoint."""

    status: str = Field(..., description="Overall system status")
    timestamp: str = Field(..., description="ISO timestamp")
    components: List[ComponentStatus] = Field(
        default_factory=list, description="Component statuses"
    )


# Export all API schemas
__all__ = [
    "HealthCheckResponse",
    "ErrorResponse",
    "QueryMetrics",
    "ComponentStatus",
    "SystemStatusResponse",
]
