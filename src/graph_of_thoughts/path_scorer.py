"""Path scoring for Graph of Thoughts using Self-RAG.

Evaluates reasoning paths based on relevance, groundedness,
and response quality using Self-RAG principles.

Classes:
    PathScorer: Scores paths based on multiple criteria

Scoring Dimensions:
    - Relevance: How well response addresses the query
    - Groundedness: How well grounded in retrieved context
    - Coherence: Internal consistency of the response
    - Completeness: Coverage of query aspects

Example:
    >>> scorer = PathScorer(llm=my_llm, rag=my_rag, config=config)
    >>> scored_path = await scorer.score_path(path)
    >>> print(f"Score: {scored_path.score:.2f}")
"""

from dataclasses import dataclass
from typing import Any

from graph_of_thoughts.models import GoTPath
from graph_of_thoughts.protocols import (
    LLMProtocol,
    RAGProtocol,
    GoTConfig,
    TracerProtocol,
)


RELEVANCE_PROMPT = """Evaluate how well this response addresses the query.

Query: {query}
Response: {response}

Score from 0.0 to 1.0:
- 0.0: Completely irrelevant
- 0.5: Partially relevant, missing key aspects
- 1.0: Fully addresses all aspects of the query

Provide only a number between 0.0 and 1.0:"""


GROUNDEDNESS_PROMPT = """Evaluate how well this response is grounded in the provided sources.

Sources:
{context}

Response: {response}

Score from 0.0 to 1.0:
- 0.0: No connection to sources, possibly hallucinated
- 0.5: Partially grounded, some claims lack support
- 1.0: Fully grounded in the provided sources

Provide only a number between 0.0 and 1.0:"""


COHERENCE_PROMPT = """Evaluate the coherence of this response.

Response: {response}

Score from 0.0 to 1.0:
- 0.0: Incoherent, contradictory, or nonsensical
- 0.5: Generally coherent with some issues
- 1.0: Perfectly coherent and well-structured

Provide only a number between 0.0 and 1.0:"""


@dataclass
class PathScore:
    """Detailed scoring breakdown for a path.

    Attributes:
        relevance: Query relevance score
        groundedness: Source groundedness score
        coherence: Response coherence score
        completeness: Coverage completeness score
        final_score: Weighted combined score
        weights: Weights used for combination
    """

    relevance: float
    groundedness: float
    coherence: float
    completeness: float
    final_score: float
    weights: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "relevance": self.relevance,
            "groundedness": self.groundedness,
            "coherence": self.coherence,
            "completeness": self.completeness,
            "final_score": self.final_score,
            "weights": self.weights,
        }


class PathScorer:
    """Scores reasoning paths using Self-RAG principles.

    Evaluates each path on multiple dimensions and combines
    scores using configurable weights.

    Attributes:
        llm: Language model for evaluation
        rag: RAG system for context retrieval
        config: GoT configuration
        tracer: Optional tracer for observability

    Example:
        >>> scorer = PathScorer(llm=my_llm, rag=my_rag)
        >>> path = await scorer.score_path(path)
        >>> if path.score >= 0.7:
        ...     print("High quality path")
    """

    DEFAULT_WEIGHTS = {
        "relevance": 0.35,
        "groundedness": 0.35,
        "coherence": 0.20,
        "completeness": 0.10,
    }

    def __init__(
        self,
        llm: LLMProtocol,
        rag: RAGProtocol | None = None,
        config: GoTConfig | None = None,
        tracer: TracerProtocol | None = None,
        weights: dict[str, float] | None = None,
    ) -> None:
        """Initialize path scorer.

        Args:
            llm: Language model for evaluation
            rag: RAG system (optional, for groundedness)
            config: Configuration
            tracer: Optional tracer
            weights: Custom scoring weights
        """
        self.llm = llm
        self.rag = rag
        self.config = config or GoTConfig()
        self.tracer = tracer
        self.weights = weights or self.DEFAULT_WEIGHTS.copy()

    async def score_path(self, path: GoTPath) -> GoTPath:
        """Score a single reasoning path.

        Args:
            path: Path to score

        Returns:
            Path with updated score and metadata
        """
        query = path.variation.query
        response = path.response

        relevance = await self._score_relevance(query, response)
        groundedness = await self._score_groundedness(query, response)
        coherence = await self._score_coherence(response)
        completeness = await self._estimate_completeness(query, response)

        final_score = self._combine_scores(
            relevance, groundedness, coherence, completeness
        )

        path.score = final_score
        path.metadata["scoring"] = PathScore(
            relevance=relevance,
            groundedness=groundedness,
            coherence=coherence,
            completeness=completeness,
            final_score=final_score,
            weights=self.weights,
        ).to_dict()

        return path

    async def score_paths(self, paths: list[GoTPath]) -> list[GoTPath]:
        """Score multiple paths.

        Args:
            paths: Paths to score

        Returns:
            Paths with updated scores
        """
        scored = []
        for path in paths:
            scored_path = await self.score_path(path)
            scored.append(scored_path)
        return scored

    async def _score_relevance(self, query: str, response: str) -> float:
        """Score response relevance to query.

        Args:
            query: The query
            response: The response

        Returns:
            Relevance score 0.0-1.0
        """
        prompt = RELEVANCE_PROMPT.format(query=query, response=response)
        return await self._get_score(prompt)

    async def _score_groundedness(
        self,
        query: str,
        response: str,
    ) -> float:
        """Score response groundedness in sources.

        Args:
            query: The query for context retrieval
            response: The response to evaluate

        Returns:
            Groundedness score 0.0-1.0
        """
        if not self.rag:
            return 0.7

        try:
            context = await self.rag.get_context(query)
            prompt = GROUNDEDNESS_PROMPT.format(
                context=context,
                response=response,
            )
            return await self._get_score(prompt)
        except Exception:
            return 0.5

    async def _score_coherence(self, response: str) -> float:
        """Score response coherence.

        Args:
            response: The response

        Returns:
            Coherence score 0.0-1.0
        """
        prompt = COHERENCE_PROMPT.format(response=response)
        return await self._get_score(prompt)

    async def _estimate_completeness(
        self,
        query: str,
        response: str,
    ) -> float:
        """Estimate response completeness.

        Uses heuristics rather than LLM for efficiency.

        Args:
            query: The query
            response: The response

        Returns:
            Completeness estimate 0.0-1.0
        """
        if not response:
            return 0.0

        query_words = set(query.lower().split())
        response_words = set(response.lower().split())

        if not query_words:
            return 0.5

        common = query_words.intersection(response_words)
        coverage = len(common) / len(query_words)

        length_score = min(1.0, len(response) / 500)

        return coverage * 0.6 + length_score * 0.4

    async def _get_score(self, prompt: str) -> float:
        """Get numeric score from LLM.

        Args:
            prompt: Scoring prompt

        Returns:
            Parsed score 0.0-1.0
        """
        try:
            result = await self.llm.generate(
                prompt,
                temperature=0.1,
                max_tokens=10,
            )
            score = float(result.strip())
            return max(0.0, min(1.0, score))
        except (ValueError, TypeError):
            return 0.5

    def _combine_scores(
        self,
        relevance: float,
        groundedness: float,
        coherence: float,
        completeness: float,
    ) -> float:
        """Combine individual scores into final score.

        Args:
            relevance: Relevance score
            groundedness: Groundedness score
            coherence: Coherence score
            completeness: Completeness score

        Returns:
            Weighted combined score
        """
        total = (
            self.weights["relevance"] * relevance
            + self.weights["groundedness"] * groundedness
            + self.weights["coherence"] * coherence
            + self.weights["completeness"] * completeness
        )
        return total
