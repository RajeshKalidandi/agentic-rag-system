import uuid
from contextvars import ContextVar
from datetime import datetime
from typing import Any, Dict, Optional

import structlog

from src.models.schemas import QueryTrace

logger = structlog.get_logger()

current_trace_id: ContextVar[str] = ContextVar("trace_id", default="")


class Tracer:
    def __init__(self):
        self.spans: Dict[str, Any] = {}
        self.start_times: Dict[str, datetime] = {}

    def start_trace(self, query: str) -> str:
        trace_id = str(uuid.uuid4())
        current_trace_id.set(trace_id)
        self.spans[trace_id] = {
            "trace_id": trace_id,
            "query": query,
            "timestamp": datetime.utcnow(),
            "spans": {},
            "cost_estimate_usd": 0.0,
            "total_latency_ms": 0,
        }
        logger.info("trace_started", trace_id=trace_id, query=query)
        return trace_id

    def start_span(self, name: str) -> None:
        trace_id = current_trace_id.get()
        if not trace_id or trace_id not in self.spans:
            return

        self.start_times[f"{trace_id}:{name}"] = datetime.utcnow()
        self.spans[trace_id]["spans"][name] = {"start_time": datetime.utcnow().isoformat()}
        logger.debug("span_started", trace_id=trace_id, span_name=name)

    def end_span(
        self,
        name: str,
        model: Optional[str] = None,
        token_usage: Optional[Dict[str, int]] = None,
        **kwargs,
    ) -> None:
        trace_id = current_trace_id.get()
        if not trace_id or trace_id not in self.spans:
            return

        start_key = f"{trace_id}:{name}"
        start_time = self.start_times.get(start_key)
        end_time = datetime.utcnow()

        if start_time:
            latency_ms = int((end_time - start_time).total_seconds() * 1000)
        else:
            latency_ms = 0

        span_data = self.spans[trace_id]["spans"][name]
        span_data.update({"end_time": end_time.isoformat(), "latency_ms": latency_ms, **kwargs})

        if model:
            span_data["model"] = model
        if token_usage:
            span_data["token_usage"] = token_usage
            cost = self._estimate_cost(model, token_usage)
            self.spans[trace_id]["cost_estimate_usd"] += cost

        logger.debug("span_ended", trace_id=trace_id, span_name=name, latency_ms=latency_ms)

    def _estimate_cost(self, model: Optional[str], token_usage: Dict[str, int]) -> float:
        # Kimi K2.5 pricing (approximate, check current rates)
        costs = {
            "kimi-k2-5": {"input": 0.002, "output": 0.006},
            "kimi-k2": {"input": 0.002, "output": 0.006},
            "kimi-k1.5": {"input": 0.001, "output": 0.003},
            # Legacy OpenAI models for reference
            "gpt-4o": {"input": 0.005, "output": 0.015},
            "gpt-4o-mini": {"input": 0.00015, "output": 0.0006},
        }
        model_costs = costs.get(model, costs["kimi-k2-5"])

        input_tokens = token_usage.get("input", 0)
        output_tokens = token_usage.get("output", 0)

        return (
            input_tokens / 1000 * model_costs["input"]
            + output_tokens / 1000 * model_costs["output"]
        )

    def end_trace(self, total_latency_ms: int) -> QueryTrace:
        trace_id = current_trace_id.get()
        if not trace_id:
            raise ValueError("No active trace")

        self.spans[trace_id]["total_latency_ms"] = total_latency_ms

        logger.info(
            "query_completed",
            trace_id=trace_id,
            query=self.spans[trace_id]["query"],
            total_latency_ms=total_latency_ms,
            cost_usd=self.spans[trace_id]["cost_estimate_usd"],
        )

        trace_data = self.spans[trace_id].copy()
        trace_data["timestamp"] = datetime.utcnow()
        return QueryTrace(**trace_data)

    def get_current_trace_id(self) -> Optional[str]:
        trace_id = current_trace_id.get()
        return trace_id if trace_id else None


tracer = Tracer()
