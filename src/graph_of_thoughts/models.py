"""Data models for Graph of Thoughts (GoT) reasoning.

This module defines the core data structures used throughout
the GoT pipeline for query variations, paths, and results.

Classes:
    QueryVariationType: Enum of variation strategies
    QueryVariation: A single query variation instance
    GoTPath: A reasoning path with score
    GoTResult: Final aggregated result

Example:
    >>> from graph_of_thoughts.models import QueryVariation, QueryVariationType
    >>> var = QueryVariation(
    ...     variation_type=QueryVariationType.TECHNICAL_DIVE,
    ...     query="Explain OAuth2 authentication flow",
    ...     rationale="Focus on technical implementation details"
    ... )
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class QueryVariationType(str, Enum):
    """Types of query variations in Graph of Thoughts.

    Each variation type represents a different reasoning perspective:

    Attributes:
        ORIGINAL: The unmodified input query
        TECHNICAL_DIVE: Deep technical analysis focus
        CONCEPTUAL_OVERVIEW: High-level conceptual understanding
        PRACTICAL_APPLICATION: Real-world use cases and examples
        EDGE_CASE_EXPLORATION: Unusual scenarios and limitations
        HISTORICAL_CONTEXT: Evolution and background
        COMPARATIVE_ANALYSIS: Comparison with alternatives
        SECURITY_FOCUSED: Security implications and risks
        PERFORMANCE_FOCUSED: Performance characteristics
        TROUBLESHOOTING: Problem diagnosis approach
    """

    ORIGINAL = "original"
    TECHNICAL_DIVE = "technical_dive"
    CONCEPTUAL_OVERVIEW = "conceptual_overview"
    PRACTICAL_APPLICATION = "practical_application"
    EDGE_CASE_EXPLORATION = "edge_case_exploration"
    HISTORICAL_CONTEXT = "historical_context"
    COMPARATIVE_ANALYSIS = "comparative_analysis"
    SECURITY_FOCUSED = "security_focused"
    PERFORMANCE_FOCUSED = "performance_focused"
    TROUBLESHOOTING = "troubleshooting"

    def __str__(self) -> str:
        """Return human-readable name."""
        return self.value.replace("_", " ").title()


@dataclass
class QueryVariation:
    """A query variation for multi-path reasoning.

    Represents a single perspective on the original query,
    with its own formulation and reasoning behind it.

    Attributes:
        variation_type: The type/strategy of this variation
        query: The reformulated query text
        rationale: Why this variation was created
        metadata: Optional additional context

    Example:
        >>> var = QueryVariation(
        ...     variation_type=QueryVariationType.SECURITY_FOCUSED,
        ...     query="What are the security risks of OAuth2?",
        ...     rationale="Analyze from security perspective"
        ... )
        >>> print(var.to_dict())
    """

    variation_type: QueryVariationType
    query: str
    rationale: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary representation.

        Returns:
            dict containing all variation data
        """
        return {
            "variation_type": self.variation_type.value,
            "query": self.query,
            "rationale": self.rationale,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "QueryVariation":
        """Create from dictionary.

        Args:
            data: Dictionary with variation data

        Returns:
            QueryVariation instance
        """
        return cls(
            variation_type=QueryVariationType(data["variation_type"]),
            query=data["query"],
            rationale=data.get("rationale", ""),
            metadata=data.get("metadata", {}),
        )


@dataclass
class GoTPath:
    """A reasoning path in Graph of Thoughts.

    Represents a single candidate response path, including its
    source variation, generated response, and quality score.

    Attributes:
        path_id: Unique identifier for this path
        variation: The source query variation
        response: The generated response text
        score: Quality score (0.0-1.0)
        sources: List of source references used
        reasoning_steps: Chain of reasoning (if available)
        metadata: Additional path metadata

    Example:
        >>> path = GoTPath(
        ...     path_id="path_001",
        ...     variation=variation,
        ...     response="OAuth2 works by...",
        ...     score=0.85,
        ...     sources=["doc_1", "doc_2"]
        ... )
    """

    path_id: str
    variation: QueryVariation
    response: str
    score: float = 0.0
    sources: list[str] = field(default_factory=list)
    reasoning_steps: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def is_high_quality(self) -> bool:
        """Check if path meets quality threshold.

        Returns:
            True if score >= 0.7 (configurable threshold)
        """
        threshold = self.metadata.get("quality_threshold", 0.7)
        return self.score >= threshold

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary representation.

        Returns:
            dict containing all path data
        """
        return {
            "path_id": self.path_id,
            "variation": self.variation.to_dict(),
            "response": self.response,
            "score": self.score,
            "sources": self.sources,
            "reasoning_steps": self.reasoning_steps,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GoTPath":
        """Create from dictionary.

        Args:
            data: Dictionary with path data

        Returns:
            GoTPath instance
        """
        return cls(
            path_id=data["path_id"],
            variation=QueryVariation.from_dict(data["variation"]),
            response=data["response"],
            score=data.get("score", 0.0),
            sources=data.get("sources", []),
            reasoning_steps=data.get("reasoning_steps", []),
            metadata=data.get("metadata", {}),
        )


@dataclass
class GoTResult:
    """Final result from Graph of Thoughts processing.

    Aggregates information from multiple reasoning paths into
    a coherent final response with confidence and traceability.

    Attributes:
        query: Original user query
        final_response: Aggregated final answer
        confidence: Overall confidence (0.0-1.0)
        paths: All candidate paths explored
        selected_paths: Paths used in final response
        aggregation_strategy: How paths were combined
        metadata: Processing metadata

    Example:
        >>> result = GoTResult(
        ...     query="How does OAuth2 work?",
        ...     final_response="OAuth2 is...",
        ...     confidence=0.92,
        ...     paths=[path1, path2, path3],
        ...     selected_paths=[path1, path2]
        ... )
    """

    query: str
    final_response: str
    confidence: float
    paths: list[GoTPath] = field(default_factory=list)
    selected_paths: list[GoTPath] = field(default_factory=list)
    aggregation_strategy: str = "weighted_average"
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def path_count(self) -> int:
        """Total number of paths explored."""
        return len(self.paths)

    @property
    def selected_count(self) -> int:
        """Number of paths used in aggregation."""
        return len(self.selected_paths)

    @property
    def average_path_score(self) -> float:
        """Average score across all paths."""
        if not self.paths:
            return 0.0
        return sum(p.score for p in self.paths) / len(self.paths)

    @property
    def idk_triggered(self) -> bool:
        """Check if IDK response was triggered."""
        return self.metadata.get("idk_triggered", False)

    def get_sources(self) -> list[str]:
        """Get all unique sources from selected paths.

        Returns:
            Deduplicated list of source references
        """
        sources: set[str] = set()
        for path in self.selected_paths:
            sources.update(path.sources)
        return sorted(sources)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary representation.

        Returns:
            dict containing all result data
        """
        return {
            "query": self.query,
            "final_response": self.final_response,
            "confidence": self.confidence,
            "paths": [p.to_dict() for p in self.paths],
            "selected_paths": [p.to_dict() for p in self.selected_paths],
            "aggregation_strategy": self.aggregation_strategy,
            "path_count": self.path_count,
            "selected_count": self.selected_count,
            "average_path_score": self.average_path_score,
            "sources": self.get_sources(),
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GoTResult":
        """Create from dictionary.

        Args:
            data: Dictionary with result data

        Returns:
            GoTResult instance
        """
        paths = [GoTPath.from_dict(p) for p in data.get("paths", [])]
        selected_paths_data = data.get("selected_paths", [])
        selected_paths = [GoTPath.from_dict(p) for p in selected_paths_data]
        return cls(
            query=data["query"],
            final_response=data["final_response"],
            confidence=data.get("confidence", 0.0),
            paths=paths,
            selected_paths=selected_paths,
            aggregation_strategy=data.get(
                "aggregation_strategy",
                "weighted_average",
            ),
            metadata=data.get("metadata", {}),
        )
