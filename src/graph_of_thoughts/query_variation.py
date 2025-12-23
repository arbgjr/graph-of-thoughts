"""Query variation generation for Graph of Thoughts.

Generates diverse query variations to explore multiple
reasoning paths for comprehensive answers.

Classes:
    QueryVariationGenerator: Creates query variations

Variation Types:
    - TECHNICAL_DIVE: Deep technical analysis
    - CONCEPTUAL_OVERVIEW: High-level understanding
    - PRACTICAL_APPLICATION: Real-world examples
    - SECURITY_FOCUSED: Security implications
    - And more...

Example:
    >>> generator = QueryVariationGenerator(llm=my_llm, config=config)
    >>> variations = await generator.generate("How does OAuth2 work?")
    >>> for var in variations:
    ...     print(f"{var.variation_type}: {var.query}")
"""

from graph_of_thoughts.models import QueryVariation, QueryVariationType
from graph_of_thoughts.protocols import LLMProtocol, GoTConfig, TracerProtocol


VARIATION_PROMPT = """Generate a {variation_type} perspective on this query.

Original Query: {query}

Instructions for {variation_type}:
{instructions}

Provide a reformulated query that approaches the topic from this perspective.
Return only the reformulated query, nothing else."""


VARIATION_INSTRUCTIONS = {
    QueryVariationType.TECHNICAL_DIVE: """
Focus on technical implementation details, architecture, and mechanisms.
Ask about how things work internally, protocols, data structures, and algorithms.""",

    QueryVariationType.CONCEPTUAL_OVERVIEW: """
Focus on high-level understanding, core concepts, and mental models.
Ask about what something is, why it exists, and its fundamental purpose.""",

    QueryVariationType.PRACTICAL_APPLICATION: """
Focus on real-world usage, examples, and hands-on implementation.
Ask about how to use it in practice, common patterns, and code examples.""",

    QueryVariationType.EDGE_CASE_EXPLORATION: """
Focus on edge cases, limitations, and unusual scenarios.
Ask about what happens in corner cases, known issues, and boundaries.""",

    QueryVariationType.HISTORICAL_CONTEXT: """
Focus on evolution, history, and background.
Ask about why it was created, how it evolved, and what problems it solved.""",

    QueryVariationType.COMPARATIVE_ANALYSIS: """
Focus on comparisons with alternatives and trade-offs.
Ask about how it compares to other solutions and when to choose it.""",

    QueryVariationType.SECURITY_FOCUSED: """
Focus on security implications, vulnerabilities, and risks.
Ask about security considerations, attack vectors, and best practices.""",

    QueryVariationType.PERFORMANCE_FOCUSED: """
Focus on performance characteristics and optimization.
Ask about efficiency, scalability, bottlenecks, and benchmarks.""",

    QueryVariationType.TROUBLESHOOTING: """
Focus on problem diagnosis and debugging.
Ask about common issues, error resolution, and debugging approaches.""",
}


class QueryVariationGenerator:
    """Generates diverse query variations for multi-path reasoning.

    Creates variations of the original query to explore different
    perspectives and reasoning paths.

    Attributes:
        llm: Language model for generation
        config: GoT configuration
        tracer: Optional tracer for observability

    Example:
        >>> generator = QueryVariationGenerator(llm=my_llm)
        >>> variations = await generator.generate(
        ...     "What is OAuth2?",
        ...     types=[QueryVariationType.TECHNICAL_DIVE, QueryVariationType.SECURITY_FOCUSED]
        ... )
    """

    def __init__(
        self,
        llm: LLMProtocol,
        config: GoTConfig | None = None,
        tracer: TracerProtocol | None = None,
    ) -> None:
        """Initialize generator.

        Args:
            llm: Language model for generation
            config: Configuration
            tracer: Optional tracer
        """
        self.llm = llm
        self.config = config or GoTConfig()
        self.tracer = tracer

    async def generate(
        self,
        query: str,
        *,
        types: list[QueryVariationType] | None = None,
        include_original: bool = True,
    ) -> list[QueryVariation]:
        """Generate query variations.

        Args:
            query: Original query
            types: Specific variation types to generate
            include_original: Whether to include original query

        Returns:
            List of QueryVariation instances
        """
        variations = []

        if include_original:
            original = QueryVariation(
                variation_type=QueryVariationType.ORIGINAL,
                query=query,
                rationale="Original user query",
            )
            variations.append(original)

        var_types = self._get_variation_types(types)

        for vtype in var_types:
            try:
                variation = await self._generate_variation(query, vtype)
                variations.append(variation)
            except Exception:
                continue

        return variations

    async def generate_single(
        self,
        query: str,
        variation_type: QueryVariationType,
    ) -> QueryVariation:
        """Generate a single variation.

        Args:
            query: Original query
            variation_type: Type of variation to generate

        Returns:
            QueryVariation instance
        """
        return await self._generate_variation(query, variation_type)

    def _get_variation_types(
        self,
        types: list[QueryVariationType] | None,
    ) -> list[QueryVariationType]:
        """Get variation types to use.

        Args:
            types: Specified types or None for defaults

        Returns:
            List of variation types
        """
        if types:
            return types

        config_types = self.config.variation_types
        result = []
        for vtype_str in config_types:
            try:
                vtype = QueryVariationType(vtype_str)
                result.append(vtype)
            except ValueError:
                continue

        if not result:
            result = [
                QueryVariationType.TECHNICAL_DIVE,
                QueryVariationType.CONCEPTUAL_OVERVIEW,
                QueryVariationType.PRACTICAL_APPLICATION,
            ]

        return result[:self.config.num_variations]

    async def _generate_variation(
        self,
        query: str,
        variation_type: QueryVariationType,
    ) -> QueryVariation:
        """Generate a single variation using LLM.

        Args:
            query: Original query
            variation_type: Type of variation

        Returns:
            Generated QueryVariation
        """
        instructions = VARIATION_INSTRUCTIONS.get(
            variation_type,
            "Reformulate the query from a different perspective.",
        )

        prompt = VARIATION_PROMPT.format(
            variation_type=str(variation_type),
            query=query,
            instructions=instructions,
        )

        generated_query = await self.llm.generate(
            prompt,
            temperature=self.config.generation_temperature,
        )

        return QueryVariation(
            variation_type=variation_type,
            query=generated_query.strip(),
            rationale=f"Generated {variation_type.value} perspective",
            metadata={"original_query": query},
        )

    async def expand_query(
        self,
        query: str,
        *,
        depth: int = 1,
    ) -> list[str]:
        """Expand query into related queries.

        Simple expansion without full variation structure.

        Args:
            query: Original query
            depth: Expansion depth (unused, for compatibility)

        Returns:
            List of expanded query strings
        """
        variations = await self.generate(query, include_original=False)
        return [v.query for v in variations]
