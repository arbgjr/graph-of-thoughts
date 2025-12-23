"""Response aggregation for Graph of Thoughts.

Combines multiple reasoning paths into a coherent final response
using various aggregation strategies.

Classes:
    ResponseAggregator: Main aggregation logic

Aggregation Strategies:
    - weighted_average: Blend responses by path score
    - best_path: Use highest-scoring path only
    - consensus: Find common elements across paths
    - hierarchical: Layer responses by variation type

Example:
    >>> aggregator = ResponseAggregator(llm=my_llm, config=config)
    >>> result = await aggregator.aggregate(paths, original_query)
"""

from dataclasses import dataclass
from typing import Any

from graph_of_thoughts.models import GoTPath, GoTResult, QueryVariationType
from graph_of_thoughts.protocols import LLMProtocol, GoTConfig, TracerProtocol


AGGREGATION_PROMPT = """You are a response synthesizer. Your task is to combine multiple perspectives
into a single, coherent response.

Original Question: {query}

Candidate Responses (with scores):
{paths_text}

Instructions:
1. Identify the strongest insights from each response
2. Combine them into a unified, coherent answer
3. Resolve any contradictions by preferring higher-scored responses
4. Maintain accuracy - do not add information not in the candidates
5. Keep the response clear and well-structured

Synthesized Response:"""


CONSENSUS_PROMPT = """Analyze these responses and identify the consensus points.

Question: {query}

Responses:
{paths_text}

Identify:
1. Points all responses agree on (high confidence)
2. Points most responses agree on (medium confidence)
3. Unique points from individual responses (lower confidence)

Return only the consensus synthesis:"""


@dataclass
class AggregationMetrics:
    """Metrics from aggregation process.

    Attributes:
        total_paths: Number of paths considered
        selected_paths: Number used in aggregation
        average_score: Mean path score
        score_variance: Score variance
        coverage: Variation type coverage
    """

    total_paths: int
    selected_paths: int
    average_score: float
    score_variance: float
    coverage: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "total_paths": self.total_paths,
            "selected_paths": self.selected_paths,
            "average_score": self.average_score,
            "score_variance": self.score_variance,
            "coverage": self.coverage,
        }


class ResponseAggregator:
    """Aggregates multiple reasoning paths into final response.

    Supports multiple aggregation strategies to combine
    candidate responses from different query variations.

    Attributes:
        llm: Language model for synthesis
        config: GoT configuration
        tracer: Optional tracer for observability

    Example:
        >>> aggregator = ResponseAggregator(llm=my_llm, config=config)
        >>> result = await aggregator.aggregate(
        ...     paths=[path1, path2, path3],
        ...     query="How does OAuth2 work?"
        ... )
        >>> print(result.confidence)
        0.87
    """

    def __init__(
        self,
        llm: LLMProtocol,
        config: GoTConfig | None = None,
        tracer: TracerProtocol | None = None,
    ) -> None:
        """Initialize aggregator.

        Args:
            llm: Language model for synthesis
            config: Configuration (uses defaults if None)
            tracer: Optional tracer for observability
        """
        self.llm = llm
        self.config = config or GoTConfig()
        self.tracer = tracer

    async def aggregate(
        self,
        paths: list[GoTPath],
        query: str,
        *,
        strategy: str | None = None,
    ) -> GoTResult:
        """Aggregate paths into final result.

        Args:
            paths: Candidate reasoning paths
            query: Original user query
            strategy: Override aggregation strategy

        Returns:
            GoTResult with synthesized response
        """
        if not paths:
            return self._empty_result(query)

        effective_strategy = strategy or self.config.aggregation_strategy
        selected = self._select_paths(paths)

        if len(selected) == 1:
            return self._single_path_result(query, selected[0], paths)

        if effective_strategy == "best_path":
            response = await self._best_path_aggregate(selected)
        elif effective_strategy == "consensus":
            response = await self._consensus_aggregate(query, selected)
        else:
            response = await self._weighted_aggregate(query, selected)

        confidence = self._calculate_confidence(selected)
        metrics = self._compute_metrics(paths, selected)

        return GoTResult(
            query=query,
            final_response=response,
            confidence=confidence,
            paths=paths,
            selected_paths=selected,
            aggregation_strategy=effective_strategy,
            metadata={
                "metrics": metrics.to_dict(),
            },
        )

    def _select_paths(self, paths: list[GoTPath]) -> list[GoTPath]:
        """Select paths for aggregation based on quality.

        Args:
            paths: All candidate paths

        Returns:
            Filtered list meeting quality threshold
        """
        threshold = self.config.high_quality_threshold
        quality_paths = [p for p in paths if p.score >= threshold]

        if len(quality_paths) >= self.config.min_paths_for_aggregation:
            return sorted(quality_paths, key=lambda p: p.score, reverse=True)

        return sorted(paths, key=lambda p: p.score, reverse=True)[
            :self.config.max_paths
        ]

    async def _weighted_aggregate(
        self,
        query: str,
        paths: list[GoTPath],
    ) -> str:
        """Aggregate using weighted synthesis.

        Args:
            query: Original query
            paths: Selected paths to aggregate

        Returns:
            Synthesized response
        """
        paths_text = self._format_paths(paths)
        prompt = AGGREGATION_PROMPT.format(
            query=query,
            paths_text=paths_text,
        )

        return await self.llm.generate(
            prompt,
            temperature=self.config.scoring_temperature,
        )

    async def _consensus_aggregate(
        self,
        query: str,
        paths: list[GoTPath],
    ) -> str:
        """Aggregate by finding consensus points.

        Args:
            query: Original query
            paths: Selected paths

        Returns:
            Consensus-based response
        """
        paths_text = self._format_paths(paths, include_scores=False)
        prompt = CONSENSUS_PROMPT.format(
            query=query,
            paths_text=paths_text,
        )

        return await self.llm.generate(
            prompt,
            temperature=self.config.scoring_temperature,
        )

    async def _best_path_aggregate(
        self,
        paths: list[GoTPath],
    ) -> str:
        """Return best path response directly.

        Args:
            paths: Selected paths (sorted by score)

        Returns:
            Best path's response
        """
        return paths[0].response

    def _format_paths(
        self,
        paths: list[GoTPath],
        include_scores: bool = True,
    ) -> str:
        """Format paths for prompt inclusion.

        Args:
            paths: Paths to format
            include_scores: Whether to include scores

        Returns:
            Formatted text representation
        """
        lines = []
        for i, path in enumerate(paths, 1):
            var_type = path.variation.variation_type.value
            if include_scores:
                header = f"[{i}] {var_type} (score: {path.score:.2f}):"
            else:
                header = f"[{i}] {var_type}:"
            lines.append(header)
            lines.append(path.response)
            lines.append("")
        return "\n".join(lines)

    def _calculate_confidence(self, paths: list[GoTPath]) -> float:
        """Calculate overall confidence from path scores.

        Uses weighted average with bias toward higher scores.

        Args:
            paths: Selected paths

        Returns:
            Confidence score 0.0-1.0
        """
        if not paths:
            return 0.0

        scores = [p.score for p in paths]
        weights = [s ** 2 for s in scores]
        total_weight = sum(weights)

        if total_weight == 0:
            return sum(scores) / len(scores)

        return sum(s * w for s, w in zip(scores, weights)) / total_weight

    def _compute_metrics(
        self,
        all_paths: list[GoTPath],
        selected: list[GoTPath],
    ) -> AggregationMetrics:
        """Compute aggregation metrics.

        Args:
            all_paths: All candidate paths
            selected: Paths used in aggregation

        Returns:
            AggregationMetrics instance
        """
        scores = [p.score for p in all_paths]
        avg = sum(scores) / len(scores) if scores else 0.0
        variance = (
            sum((s - avg) ** 2 for s in scores) / len(scores)
            if scores else 0.0
        )

        coverage: dict[str, int] = {}
        for path in all_paths:
            vtype = path.variation.variation_type.value
            coverage[vtype] = coverage.get(vtype, 0) + 1

        return AggregationMetrics(
            total_paths=len(all_paths),
            selected_paths=len(selected),
            average_score=avg,
            score_variance=variance,
            coverage=coverage,
        )

    def _empty_result(self, query: str) -> GoTResult:
        """Create empty result for no-path scenario.

        Args:
            query: Original query

        Returns:
            GoTResult with empty response
        """
        return GoTResult(
            query=query,
            final_response="",
            confidence=0.0,
            paths=[],
            selected_paths=[],
            metadata={"empty": True},
        )

    def _single_path_result(
        self,
        query: str,
        path: GoTPath,
        all_paths: list[GoTPath],
    ) -> GoTResult:
        """Create result from single path.

        Args:
            query: Original query
            path: The single selected path
            all_paths: All candidate paths

        Returns:
            GoTResult using single path
        """
        return GoTResult(
            query=query,
            final_response=path.response,
            confidence=path.score,
            paths=all_paths,
            selected_paths=[path],
            aggregation_strategy="single_path",
            metadata={"single_path": True},
        )
