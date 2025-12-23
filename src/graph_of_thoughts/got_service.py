"""Graph of Thoughts main service orchestrator.

Coordinates the full GoT pipeline: variation generation,
path exploration, scoring, and response aggregation.

Classes:
    GraphOfThoughtsService: Main orchestrator

Example:
    >>> got = GraphOfThoughtsService(llm=my_llm, rag=my_rag)
    >>> result = await got.process("How does OAuth2 work?")
    >>> print(result.final_response)
"""

import asyncio
import uuid
from typing import Any

from graph_of_thoughts.models import (
    GoTPath,
    GoTResult,
    QueryVariation,
    QueryVariationType,
)
from graph_of_thoughts.protocols import (
    LLMProtocol,
    RAGProtocol,
    IDKProtocol,
    TracerProtocol,
    GoTConfig,
    NullTracer,
)
from graph_of_thoughts.aggregator import ResponseAggregator
from graph_of_thoughts.path_scorer import PathScorer
from graph_of_thoughts.query_variation import QueryVariationGenerator


GENERATION_PROMPT = """Answer the following question based on the provided context.

Context:
{context}

Question: {query}

Instructions:
1. Answer based on the context provided
2. If context is insufficient, acknowledge limitations
3. Be clear, accurate, and helpful
4. Structure your response appropriately

Answer:"""


class GraphOfThoughtsService:
    """Main Graph of Thoughts service orchestrator.

    Coordinates the multi-path reasoning pipeline:
    1. Generate query variations
    2. Explore paths for each variation
    3. Score paths using Self-RAG
    4. Aggregate into final response

    Attributes:
        llm: Language model provider
        rag: RAG system for retrieval
        idk: IDK detection service
        config: GoT configuration
        tracer: Observability tracer

    Example:
        >>> got = GraphOfThoughtsService(
        ...     llm=my_llm,
        ...     rag=my_rag,
        ...     config=GoTConfig(num_variations=5)
        ... )
        >>> result = await got.process("What is OAuth2?")
        >>> print(f"Confidence: {result.confidence:.2f}")
    """

    def __init__(
        self,
        llm: LLMProtocol,
        rag: RAGProtocol | None = None,
        idk: IDKProtocol | None = None,
        config: GoTConfig | None = None,
        tracer: TracerProtocol | None = None,
    ) -> None:
        """Initialize Graph of Thoughts service.

        Args:
            llm: Language model provider
            rag: RAG system (optional)
            idk: IDK detection (optional)
            config: Configuration
            tracer: Observability tracer
        """
        self.llm = llm
        self.rag = rag
        self.idk = idk
        self.config = config or GoTConfig()
        self.tracer = tracer or NullTracer()

        self.variation_generator = QueryVariationGenerator(
            llm=llm,
            config=self.config,
            tracer=self.tracer,
        )
        self.path_scorer = PathScorer(
            llm=llm,
            rag=rag,
            config=self.config,
            tracer=self.tracer,
        )
        self.aggregator = ResponseAggregator(
            llm=llm,
            config=self.config,
            tracer=self.tracer,
        )

    async def process(
        self,
        query: str,
        *,
        session_id: str | None = None,
        context: str | None = None,
        variation_types: list[QueryVariationType] | None = None,
    ) -> GoTResult:
        """Process query through Graph of Thoughts pipeline.

        Args:
            query: User query to process
            session_id: Optional session identifier
            context: Optional pre-fetched context
            variation_types: Specific variation types to use

        Returns:
            GoTResult with aggregated response
        """
        run_id = session_id or str(uuid.uuid4())[:8]

        self.tracer.log(
            "got_process_start",
            data={"query": query, "run_id": run_id},
        )

        variations = await self._generate_variations(
            query, variation_types
        )

        paths = await self._explore_paths(
            variations, context, run_id
        )

        scored_paths = await self._score_paths(paths)

        if await self._should_trigger_idk(query, scored_paths):
            return await self._create_idk_result(query, scored_paths)

        result = await self.aggregator.aggregate(scored_paths, query)
        result.metadata["run_id"] = run_id

        self.tracer.log(
            "got_process_complete",
            data={
                "run_id": run_id,
                "path_count": len(paths),
                "confidence": result.confidence,
            },
        )

        return result

    async def process_simple(
        self,
        query: str,
        *,
        context: str | None = None,
    ) -> str:
        """Simplified processing returning just the response.

        Args:
            query: User query
            context: Optional context

        Returns:
            Final response string
        """
        result = await self.process(query, context=context)
        return result.final_response

    async def _generate_variations(
        self,
        query: str,
        types: list[QueryVariationType] | None,
    ) -> list[QueryVariation]:
        """Generate query variations.

        Args:
            query: Original query
            types: Optional specific types

        Returns:
            List of variations
        """
        return await self.variation_generator.generate(
            query,
            types=types,
            include_original=True,
        )

    async def _explore_paths(
        self,
        variations: list[QueryVariation],
        context: str | None,
        run_id: str,
    ) -> list[GoTPath]:
        """Explore reasoning paths for each variation.

        Args:
            variations: Query variations to explore
            context: Optional pre-fetched context
            run_id: Run identifier

        Returns:
            List of explored paths
        """
        if self.config.parallel_execution:
            paths = await self._explore_parallel(variations, context, run_id)
        else:
            paths = await self._explore_sequential(variations, context, run_id)

        return paths

    async def _explore_parallel(
        self,
        variations: list[QueryVariation],
        context: str | None,
        run_id: str,
    ) -> list[GoTPath]:
        """Explore paths in parallel.

        Args:
            variations: Variations to explore
            context: Optional context
            run_id: Run identifier

        Returns:
            List of paths
        """
        tasks = [
            self._explore_single(var, context, run_id, i)
            for i, var in enumerate(variations)
        ]

        results = await asyncio.gather(*tasks, return_exceptions=True)

        paths = []
        for result in results:
            if isinstance(result, GoTPath):
                paths.append(result)

        return paths

    async def _explore_sequential(
        self,
        variations: list[QueryVariation],
        context: str | None,
        run_id: str,
    ) -> list[GoTPath]:
        """Explore paths sequentially.

        Args:
            variations: Variations to explore
            context: Optional context
            run_id: Run identifier

        Returns:
            List of paths
        """
        paths = []
        for i, var in enumerate(variations):
            try:
                path = await self._explore_single(var, context, run_id, i)
                paths.append(path)
            except Exception:
                continue
        return paths

    async def _explore_single(
        self,
        variation: QueryVariation,
        context: str | None,
        run_id: str,
        index: int,
    ) -> GoTPath:
        """Explore a single reasoning path.

        Args:
            variation: Query variation
            context: Optional context
            run_id: Run identifier
            index: Path index

        Returns:
            Explored GoTPath
        """
        path_id = f"{run_id}_path_{index}"

        if context is None and self.rag:
            context = await self.rag.get_context(variation.query)

        prompt = GENERATION_PROMPT.format(
            context=context or "No additional context available.",
            query=variation.query,
        )

        response = await self.llm.generate(
            prompt,
            temperature=self.config.generation_temperature,
        )

        sources = []
        if self.rag:
            try:
                docs = await self.rag.search(variation.query, k=3)
                sources = [
                    doc.get("metadata", {}).get("source", f"doc_{i}")
                    for i, doc in enumerate(docs)
                ]
            except Exception:
                pass

        return GoTPath(
            path_id=path_id,
            variation=variation,
            response=response,
            score=0.0,
            sources=sources,
            metadata={"index": index},
        )

    async def _score_paths(
        self,
        paths: list[GoTPath],
    ) -> list[GoTPath]:
        """Score all paths.

        Args:
            paths: Paths to score

        Returns:
            Scored paths
        """
        return await self.path_scorer.score_paths(paths)

    async def _should_trigger_idk(
        self,
        query: str,
        paths: list[GoTPath],
    ) -> bool:
        """Check if IDK response should be triggered.

        Args:
            query: Original query
            paths: Scored paths

        Returns:
            True if IDK should be triggered
        """
        if not self.idk:
            return False

        if not paths:
            return True

        avg_score = sum(p.score for p in paths) / len(paths)

        if avg_score < self.config.idk_threshold:
            context = " ".join(p.response for p in paths[:3])
            return await self.idk.should_trigger_idk(
                query, context, avg_score
            )

        return False

    async def _create_idk_result(
        self,
        query: str,
        paths: list[GoTPath],
    ) -> GoTResult:
        """Create IDK result.

        Args:
            query: Original query
            paths: Scored paths

        Returns:
            GoTResult with IDK response
        """
        if self.idk:
            idk_response = await self.idk.generate_idk_response(
                query,
                reason="Low confidence across all reasoning paths",
            )
        else:
            idk_response = (
                "I don't have enough information to answer this question "
                "confidently. Please provide more context or try rephrasing."
            )

        return GoTResult(
            query=query,
            final_response=idk_response,
            confidence=0.0,
            paths=paths,
            selected_paths=[],
            metadata={"idk_triggered": True},
        )

    def get_stats(self) -> dict[str, Any]:
        """Get service statistics.

        Returns:
            Dictionary with service stats
        """
        return {
            "config": self.config.to_dict(),
            "has_rag": self.rag is not None,
            "has_idk": self.idk is not None,
            "has_tracer": not isinstance(self.tracer, NullTracer),
        }
