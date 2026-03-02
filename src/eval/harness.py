"""Evaluation harness for running RAG system evaluation."""

import asyncio
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.core.bm25_retriever import BM25Retriever
from src.core.embedding_model import EmbeddingModel
from src.core.generator import AnswerGenerator
from src.core.reranker import Reranker
from src.core.retriever import HybridRetriever
from src.core.router import QueryRouter
from src.eval.judge import LLMJudge
from src.eval.metrics import (
    calculate_citation_coverage,
    calculate_metrics,
    calculate_retrieval_precision,
    calculate_retrieval_recall,
)
from src.models.schemas import DocumentChunk, EvaluationReport, GoldenDataset, GoldenQuery
from src.observability.tracer import tracer
from src.storage.vector_db import ChromaDBStore


class EvaluationHarness:
    """Runs evaluation of RAG system against golden dataset."""

    def __init__(self, dataset_path: str):
        self.dataset_path = Path(dataset_path)
        self.judge = LLMJudge()
        self.results: List[Dict[str, Any]] = []

        # Initialize RAG components
        self.vector_db = ChromaDBStore()
        self.embedding_model = EmbeddingModel()
        self.bm25 = BM25Retriever()
        self.retriever = HybridRetriever(
            vector_db=self.vector_db,
            embedding_model=self.embedding_model,
            bm25_retriever=self.bm25,
            alpha=0.7,
        )
        self.reranker = Reranker()
        self.generator = AnswerGenerator()
        self.router = QueryRouter()

    async def run(self) -> EvaluationReport:
        """Run evaluation on the golden dataset.

        Returns:
            EvaluationReport with aggregated metrics
        """
        # Load dataset
        with open(self.dataset_path) as f:
            data = json.load(f)
        dataset = GoldenDataset(**data)

        # Initialize BM25 with any existing documents
        await self._initialize_bm25()

        # Run evaluation on each query
        for query in dataset.queries:
            result = await self._evaluate_query(query)
            self.results.append(result)

        # Calculate metrics
        metrics = calculate_metrics(self.results)

        return EvaluationReport(
            dataset_id=dataset.dataset_id,
            run_timestamp=datetime.utcnow(),
            total_queries=len(dataset.queries),
            metrics=metrics,
            results=self.results,
        )

    async def _initialize_bm25(self) -> None:
        """Initialize BM25 retriever with indexed documents."""
        try:
            # Get all chunks from vector DB
            all_chunks = await self.vector_db.get_all_chunks()
            if all_chunks:
                self.bm25.index(all_chunks)
        except Exception:
            # If no documents indexed yet, BM25 will be empty
            pass

    async def _evaluate_query(self, query: GoldenQuery) -> Dict[str, Any]:
        """Evaluate a single query.

        Args:
            query: The golden query to evaluate

        Returns:
            Dictionary with evaluation results
        """
        start_time = time.time()

        try:
            # Run through RAG pipeline
            trace_id = tracer.start_trace(query.query)

            # Route the query
            tracer.start_span("router")
            route_result = await self.router.route(query.query)
            tracer.end_span(
                "router",
                model=self.router.model,
                token_usage={"input": len(query.query), "output": 20},
            )

            # Retrieve documents
            tracer.start_span("retrieval")
            retrieval_results = await self.retriever.retrieve(query.query)
            tracer.end_span(
                "retrieval",
                dense_results=len(retrieval_results.dense_results),
                bm25_results=len(retrieval_results.bm25_results),
                fusion_results=len(retrieval_results.fused_results),
            )

            # Rerank
            tracer.start_span("reranking")
            chunks_to_rerank = [r.chunk for r in retrieval_results.fused_results[:20]]
            reranked = self.reranker.rerank(query.query, chunks_to_rerank, top_k=5)
            tracer.end_span("reranking", chunks_reranked=len(chunks_to_rerank), top_k=5)

            # Generate answer
            tracer.start_span("generation")
            chunks = [r.chunk for r in reranked[:5]]

            if chunks:
                answer = await self.generator.generate(query.query, chunks)
            else:
                # No chunks retrieved
                answer = type(
                    "obj",
                    (object,),
                    {
                        "answer": "INSUFFICIENT EVIDENCE",
                        "citations": [],
                        "confidence": 0.0,
                        "model_used": "none",
                        "token_usage": {"input": 0, "output": 0},
                    },
                )()

            tracer.end_span("generation", model=answer.model_used, token_usage=answer.token_usage)

            # Calculate latency
            latency_ms = int((time.time() - start_time) * 1000)
            tracer.end_trace(latency_ms)

            # Get cost from trace
            cost_usd = tracer.spans.get(trace_id, {}).get("cost_estimate_usd", 0.0)

            # Format context for evaluation
            context = "\n\n".join([c.content for c in chunks])

            # Evaluate with judge
            faithfulness = await self.judge.evaluate_faithfulness(answer.answer, context)

            relevance = await self.judge.evaluate_relevance(answer.answer, query.expected_answer)

            (
                has_hallucination,
                hallucination_confidence,
            ) = await self.judge.check_hallucination(
                answer.answer,
                context,
                [c.model_dump() for c in answer.citations] if hasattr(answer, "citations") else [],
            )

            # Calculate retrieval metrics
            retrieved_ids = [r.chunk.id for r in reranked[:5]]
            precision = calculate_retrieval_precision(retrieved_ids, query.expected_sources, k=5)
            recall = calculate_retrieval_recall(retrieved_ids, query.expected_sources)

            # Calculate citation coverage
            coverage = calculate_citation_coverage(
                answer.answer,
                [c.model_dump() for c in answer.citations] if hasattr(answer, "citations") else [],
            )

            return {
                "query_id": query.id,
                "query": query.query,
                "expected_answer": query.expected_answer,
                "generated_answer": answer.answer,
                "faithfulness": faithfulness,
                "relevance": relevance,
                "retrieval_precision": precision,
                "retrieval_recall": recall,
                "has_hallucination": has_hallucination,
                "hallucination_confidence": hallucination_confidence,
                "citation_coverage": coverage,
                "latency_ms": latency_ms,
                "cost_usd": cost_usd,
                "confidence": answer.confidence if hasattr(answer, "confidence") else 0.0,
                "difficulty": query.difficulty,
            }

        except Exception as e:
            # Return failed result
            latency_ms = int((time.time() - start_time) * 1000)
            return {
                "query_id": query.id,
                "query": query.query,
                "expected_answer": query.expected_answer,
                "generated_answer": f"ERROR: {str(e)}",
                "faithfulness": 0.0,
                "relevance": 0.0,
                "retrieval_precision": 0.0,
                "retrieval_recall": 0.0,
                "has_hallucination": True,
                "hallucination_confidence": 1.0,
                "citation_coverage": 0.0,
                "latency_ms": latency_ms,
                "cost_usd": 0.0,
                "confidence": 0.0,
                "difficulty": query.difficulty,
                "error": str(e),
            }
