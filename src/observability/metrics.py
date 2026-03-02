from typing import Optional

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)


class MetricsCollector:
    def __init__(self, registry: Optional[CollectorRegistry] = None):
        self.registry = registry or CollectorRegistry()

        self.query_latency = Histogram(
            "query_latency_seconds",
            "Query latency in seconds",
            buckets=[0.1, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0],
            registry=self.registry,
        )

        self.hallucination_rate = Gauge(
            "hallucination_rate",
            "Percentage of queries with hallucinations",
            registry=self.registry,
        )

        self.citation_coverage = Gauge(
            "citation_coverage",
            "Average citation coverage percentage",
            registry=self.registry,
        )

        self.query_cost_dollars = Counter(
            "query_cost_dollars_total",
            "Total query cost in USD",
            registry=self.registry,
        )

        self.tool_executions = Counter(
            "tool_executions_total",
            "Total tool executions",
            ["tool_name", "status"],
            registry=self.registry,
        )

        self.reflection_triggers = Counter(
            "reflection_triggers_total",
            "Total reflection triggers",
            registry=self.registry,
        )

        self.cache_hits = Counter(
            "cache_hits_total",
            "Total cache hits",
            ["cache_type"],
            registry=self.registry,
        )

        self.cache_misses = Counter(
            "cache_misses_total",
            "Total cache misses",
            ["cache_type"],
            registry=self.registry,
        )

    def record_query_latency(self, latency_seconds: float) -> None:
        self.query_latency.observe(latency_seconds)

    def record_hallucination_rate(self, rate: float) -> None:
        self.hallucination_rate.set(rate)

    def record_citation_coverage(self, coverage: float) -> None:
        self.citation_coverage.set(coverage)

    def record_query_cost(self, cost_usd: float) -> None:
        self.query_cost_dollars.inc(cost_usd)

    def record_tool_execution(self, tool_name: str, success: bool) -> None:
        status = "success" if success else "failure"
        self.tool_executions.labels(tool_name=tool_name, status=status).inc()

    def record_reflection_trigger(self) -> None:
        self.reflection_triggers.inc()

    def record_cache_hit(self, cache_type: str) -> None:
        self.cache_hits.labels(cache_type=cache_type).inc()

    def record_cache_miss(self, cache_type: str) -> None:
        self.cache_misses.labels(cache_type=cache_type).inc()

    def get_prometheus_metrics(self) -> bytes:
        return generate_latest(self.registry)


metrics = MetricsCollector()
