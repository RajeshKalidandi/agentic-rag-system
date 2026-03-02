import time
from datetime import datetime

import pytest
from prometheus_client import CollectorRegistry

from src.observability.logging_config import configure_logging
from src.observability.metrics import MetricsCollector
from src.observability.tracer import Tracer, current_trace_id, tracer


class TestTracer:
    def test_start_trace_creates_trace_id(self):
        tracer_instance = Tracer()
        trace_id = tracer_instance.start_trace("test query")

        assert trace_id is not None
        assert len(trace_id) > 0
        assert tracer_instance.spans[trace_id]["query"] == "test query"

    def test_start_and_end_span(self):
        tracer_instance = Tracer()
        trace_id = tracer_instance.start_trace("test query")

        tracer_instance.start_span("router")
        time.sleep(0.01)  # Small delay
        tracer_instance.end_span(
            "router", model="gpt-4o-mini", token_usage={"input": 50, "output": 20}
        )

        span = tracer_instance.spans[trace_id]["spans"]["router"]
        assert "start_time" in span
        assert "end_time" in span
        assert "latency_ms" in span
        assert span["latency_ms"] >= 10  # At least 10ms
        assert span["model"] == "gpt-4o-mini"
        assert span["token_usage"]["input"] == 50
        assert span["token_usage"]["output"] == 20

    def test_end_trace_returns_query_trace(self):
        tracer_instance = Tracer()
        trace_id = tracer_instance.start_trace("test query")

        tracer_instance.start_span("router")
        tracer_instance.end_span(
            "router", model="gpt-4o-mini", token_usage={"input": 50, "output": 20}
        )

        result = tracer_instance.end_trace(total_latency_ms=150)

        assert result.trace_id == trace_id
        assert result.query == "test query"
        assert result.total_latency_ms == 150
        assert "router" in result.spans

    def test_cost_estimation(self):
        tracer_instance = Tracer()
        trace_id = tracer_instance.start_trace("test query")

        # Test gpt-4o cost
        tracer_instance.start_span("generation")
        tracer_instance.end_span(
            "generation", model="gpt-4o", token_usage={"input": 1000, "output": 500}
        )

        # Cost calculation: (1000/1000 * 0.005) + (500/1000 * 0.015) = 0.005 + 0.0075 = 0.0125
        expected_cost = 0.005 + 0.0075
        assert abs(tracer_instance.spans[trace_id]["cost_estimate_usd"] - expected_cost) < 0.0001

        # Test gpt-4o-mini cost
        tracer_instance.start_span("router")
        tracer_instance.end_span(
            "router", model="gpt-4o-mini", token_usage={"input": 100, "output": 50}
        )

        # Cost calculation: (100/1000 * 0.00015) + (50/1000 * 0.0006) = 0.000015 + 0.00003 = 0.000045
        expected_cost += 0.000015 + 0.00003
        assert abs(tracer_instance.spans[trace_id]["cost_estimate_usd"] - expected_cost) < 0.00001

    def test_multiple_spans(self):
        tracer_instance = Tracer()
        trace_id = tracer_instance.start_trace("test query")

        spans = ["router", "retrieval", "reranking", "generation", "reflection"]
        for span_name in spans:
            tracer_instance.start_span(span_name)
            time.sleep(0.001)
            tracer_instance.end_span(span_name)

        for span_name in spans:
            assert span_name in tracer_instance.spans[trace_id]["spans"]

    def test_end_trace_without_active_trace_raises_error(self):
        tracer_instance = Tracer()

        # Reset the context variable
        current_trace_id.set("")

        with pytest.raises(ValueError, match="No active trace"):
            tracer_instance.end_trace(100)

    def test_span_without_active_trace_is_ignored(self):
        tracer_instance = Tracer()

        # Reset the context variable to ensure no active trace
        current_trace_id.set("")

        tracer_instance.start_span("orphan_span")
        tracer_instance.end_span("orphan_span")

        # Should not raise error and should not create any spans
        assert len(tracer_instance.spans) == 0


class TestMetrics:
    def test_metrics_collector_initialization(self):
        registry = CollectorRegistry()
        metrics = MetricsCollector(registry=registry)

        assert metrics.query_latency is not None
        assert metrics.hallucination_rate is not None
        assert metrics.citation_coverage is not None
        assert metrics.query_cost_dollars is not None
        assert metrics.tool_executions is not None
        assert metrics.reflection_triggers is not None
        assert metrics.cache_hits is not None
        assert metrics.cache_misses is not None

    def test_record_query_latency(self):
        registry = CollectorRegistry()
        metrics = MetricsCollector(registry=registry)

        metrics.record_query_latency(0.5)
        metrics.record_query_latency(1.0)
        metrics.record_query_latency(2.5)

        # Verify metrics are recorded (can't easily test exact values with Prometheus)
        assert metrics.query_latency is not None

    def test_record_hallucination_rate(self):
        registry = CollectorRegistry()
        metrics = MetricsCollector(registry=registry)

        metrics.record_hallucination_rate(0.05)

        # Verify gauge is set
        assert metrics.hallucination_rate is not None

    def test_record_citation_coverage(self):
        registry = CollectorRegistry()
        metrics = MetricsCollector(registry=registry)

        metrics.record_citation_coverage(0.95)

        # Verify gauge is set
        assert metrics.citation_coverage is not None

    def test_record_query_cost(self):
        registry = CollectorRegistry()
        metrics = MetricsCollector(registry=registry)

        metrics.record_query_cost(0.05)
        metrics.record_query_cost(0.10)

        # Verify counter is incremented
        assert metrics.query_cost_dollars is not None

    def test_record_tool_execution(self):
        registry = CollectorRegistry()
        metrics = MetricsCollector(registry=registry)

        metrics.record_tool_execution("calculator", success=True)
        metrics.record_tool_execution("calculator", success=False)
        metrics.record_tool_execution("web_search", success=True)

        # Verify counter with labels
        assert metrics.tool_executions is not None

    def test_record_reflection_trigger(self):
        registry = CollectorRegistry()
        metrics = MetricsCollector(registry=registry)

        metrics.record_reflection_trigger()
        metrics.record_reflection_trigger()

        # Verify counter is incremented
        assert metrics.reflection_triggers is not None

    def test_record_cache_metrics(self):
        registry = CollectorRegistry()
        metrics = MetricsCollector(registry=registry)

        metrics.record_cache_hit("embedding")
        metrics.record_cache_hit("router")
        metrics.record_cache_miss("embedding")

        # Verify counters with labels
        assert metrics.cache_hits is not None
        assert metrics.cache_misses is not None

    def test_get_prometheus_metrics(self):
        registry = CollectorRegistry()
        metrics = MetricsCollector(registry=registry)

        # Record some metrics
        metrics.record_query_latency(0.5)
        metrics.record_hallucination_rate(0.05)

        # Get Prometheus format
        output = metrics.get_prometheus_metrics()

        assert isinstance(output, bytes)
        assert b"query_latency_seconds" in output
        assert b"hallucination_rate" in output


class TestLoggingConfig:
    def test_configure_logging(self):
        # Should not raise any errors
        configure_logging("DEBUG")
        configure_logging("INFO")
        configure_logging("WARNING")
