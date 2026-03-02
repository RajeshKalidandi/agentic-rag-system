"""CLI entry point for evaluation harness."""

import argparse
import asyncio
import json
import sys
from datetime import datetime
from pathlib import Path

from src.eval.harness import EvaluationHarness
from src.models.schemas import EvaluationReport


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(description="Run RAG system evaluation against golden dataset")
    parser.add_argument("--dataset", required=True, help="Path to golden dataset JSON file")
    parser.add_argument(
        "--output",
        default="reports/eval_report.json",
        help="Path to save evaluation report (default: reports/eval_report.json)",
    )
    parser.add_argument(
        "--baseline",
        default=None,
        help="Path to baseline report for CI gate comparison",
    )
    parser.add_argument("--verbose", "-v", action="store_true", help="Print detailed results")

    args = parser.parse_args()

    # Validate dataset exists
    if not Path(args.dataset).exists():
        print(f"Error: Dataset file not found: {args.dataset}", file=sys.stderr)
        sys.exit(1)

    # Run evaluation
    print(f"Starting evaluation with dataset: {args.dataset}")
    print(f"Output will be saved to: {args.output}")
    print("-" * 60)

    harness = EvaluationHarness(args.dataset)
    report = asyncio.run(harness.run())

    # Save report
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        json.dump(report.model_dump(), f, indent=2, default=str)

    # Print summary
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    print(f"Dataset: {report.dataset_id}")
    print(f"Total Queries: {report.total_queries}")
    print(f"Timestamp: {report.run_timestamp}")
    print("\nMETRICS:")
    print(f"  Faithfulness:          {report.metrics.faithfulness:.3f}")
    print(f"  Answer Relevance:      {report.metrics.answer_relevance:.3f}")
    print(f"  Retrieval Precision:   {report.metrics.retrieval_precision_at_k:.3f}")
    print(f"  Retrieval Recall:      {report.metrics.retrieval_recall:.3f}")
    print(f"  Hallucination Rate:    {report.metrics.hallucination_rate:.3f}")
    print(f"  Citation Coverage:     {report.metrics.citation_coverage:.3f}")
    print(f"  Average Cost:          ${report.metrics.avg_cost_usd:.4f}")
    print(f"  P50 Latency:           {report.metrics.p50_latency_ms}ms")
    print(f"  P95 Latency:           {report.metrics.p95_latency_ms}ms")
    print("=" * 60)

    # Verbose output
    if args.verbose:
        print("\nDETAILED RESULTS:")
        print("-" * 60)
        for result in report.results:
            print(f"\nQuery ID: {result.get('query_id')}")
            print(f"  Query: {result.get('query')}")
            print(f"  Expected: {result.get('expected_answer')}")
            print(f"  Generated: {result.get('generated_answer', '')[:100]}...")
            print(f"  Faithfulness: {result.get('faithfulness', 0):.3f}")
            print(f"  Relevance: {result.get('relevance', 0):.3f}")
            print(f"  Latency: {result.get('latency_ms', 0)}ms")

    # CI gate checks if baseline provided
    if args.baseline:
        print("\nCI GATE CHECKS:")
        print("-" * 60)

        try:
            with open(args.baseline) as f:
                baseline = json.load(f)

            baseline_metrics = baseline.get("metrics", {})

            # Check faithfulness (must not drop > 5%)
            baseline_faith = baseline_metrics.get("faithfulness", 0.9)
            current_faith = report.metrics.faithfulness
            faith_threshold = 0.95 * baseline_faith

            if current_faith < faith_threshold:
                print(f"❌ FAITHFULNESS REGRESSION: {current_faith:.3f} < {faith_threshold:.3f}")
                sys.exit(1)
            else:
                print(f"✓ Faithfulness: {current_faith:.3f} >= {faith_threshold:.3f}")

            # Check latency (must not increase > 20%)
            baseline_p95 = baseline_metrics.get("p95_latency_ms", 3000)
            current_p95 = report.metrics.p95_latency_ms
            latency_threshold = 1.20 * baseline_p95

            if current_p95 > latency_threshold:
                print(f"❌ LATENCY REGRESSION: {current_p95}ms > {latency_threshold}ms")
                sys.exit(1)
            else:
                print(f"✓ P95 Latency: {current_p95}ms <= {latency_threshold}ms")

            # Check cost (must not increase > 15%)
            baseline_cost = baseline_metrics.get("avg_cost_usd", 0.10)
            current_cost = report.metrics.avg_cost_usd
            cost_threshold = 1.15 * baseline_cost

            if current_cost > cost_threshold:
                print(f"❌ COST REGRESSION: ${current_cost:.4f} > ${cost_threshold:.4f}")
                sys.exit(1)
            else:
                print(f"✓ Average Cost: ${current_cost:.4f} <= ${cost_threshold:.4f}")

            print("\n✅ ALL CI GATES PASSED!")

        except FileNotFoundError:
            print(f"Warning: Baseline file not found: {args.baseline}")
        except Exception as e:
            print(f"Error during CI gate checks: {e}")
            sys.exit(1)

    print(f"\nReport saved to: {output_path}")
    print("Evaluation complete!")


if __name__ == "__main__":
    main()
