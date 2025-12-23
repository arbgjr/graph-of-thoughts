"""Protocol definitions for Graph of Thoughts dependencies.

This module defines abstract protocols that allow GoT to be used
independently of specific implementations (LLM providers, RAG systems, etc).

Protocols defined:
    - LLMProtocol: Language model interface
    - RAGProtocol: Retrieval-augmented generation interface
    - IDKProtocol: "I Don't Know" detection interface
    - TracerProtocol: Observability/tracing interface
    - GoTConfig: Configuration container

Example:
    >>> class MyLLM:
    ...     async def generate(self, prompt: str, **kwargs) -> str:
    ...         return "response"
    ...
    >>> # MyLLM satisfies LLMProtocol implicitly
    >>> got = GraphOfThoughtsService(llm=MyLLM(), config=config)
"""

from dataclasses import dataclass, field
from typing import Protocol, Any, TypeVar, runtime_checkable


T = TypeVar("T")


@runtime_checkable
class LLMProtocol(Protocol):
    """Protocol for language model providers.

    Any LLM provider implementing these methods can be used
    with Graph of Thoughts for generation and reasoning.

    Required methods:
        generate: Generate text from prompt
        generate_structured: Generate with schema validation

    Example:
        >>> class OpenAIProvider:
        ...     async def generate(self, prompt: str, **kwargs) -> str:
        ...         return await self.client.chat(prompt)
        ...
        ...     async def generate_structured(
        ...         self, prompt: str, schema: type[T], **kwargs
        ...     ) -> T:
        ...         return await self.client.parse(prompt, schema)
    """

    async def generate(
        self,
        prompt: str,
        *,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> str:
        """Generate text response from prompt.

        Args:
            prompt: Input prompt text
            temperature: Sampling temperature (0.0-2.0)
            max_tokens: Maximum tokens to generate
            **kwargs: Provider-specific options

        Returns:
            Generated text response
        """
        ...

    async def generate_structured(
        self,
        prompt: str,
        response_schema: type[T],
        *,
        temperature: float = 0.3,
        **kwargs: Any,
    ) -> T:
        """Generate structured response matching schema.

        Args:
            prompt: Input prompt text
            response_schema: Pydantic model or dataclass for response
            temperature: Lower temperature for consistent structure
            **kwargs: Provider-specific options

        Returns:
            Parsed response matching schema
        """
        ...


@runtime_checkable
class RAGProtocol(Protocol):
    """Protocol for retrieval-augmented generation systems.

    Any RAG implementation providing search and context
    retrieval can be used with Graph of Thoughts.

    Required methods:
        search: Semantic search for relevant documents
        get_context: Build context from search results

    Example:
        >>> class MyRAG:
        ...     async def search(self, query: str, k: int = 5) -> list[dict]:
        ...         return await self.vectorstore.similarity_search(query, k=k)
    """

    async def search(
        self,
        query: str,
        *,
        k: int = 5,
        filters: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """Search for relevant documents.

        Args:
            query: Search query text
            k: Number of results to return
            filters: Optional metadata filters
            **kwargs: Implementation-specific options

        Returns:
            List of document dicts with 'content', 'metadata', 'score'
        """
        ...

    async def get_context(
        self,
        query: str,
        *,
        max_tokens: int = 4000,
        **kwargs: Any,
    ) -> str:
        """Build context string from relevant documents.

        Args:
            query: Query to build context for
            max_tokens: Maximum context length
            **kwargs: Implementation-specific options

        Returns:
            Formatted context string
        """
        ...


@runtime_checkable
class IDKProtocol(Protocol):
    """Protocol for "I Don't Know" detection.

    Detects when the system should admit uncertainty
    rather than generating potentially incorrect answers.

    Required methods:
        should_trigger_idk: Check if IDK response needed
        generate_idk_response: Create appropriate IDK message

    Example:
        >>> class MyIDK:
        ...     async def should_trigger_idk(
        ...         self, query: str, context: str, confidence: float
        ...     ) -> bool:
        ...         return confidence < 0.5 and not self._has_sources(context)
    """

    async def should_trigger_idk(
        self,
        query: str,
        context: str,
        confidence: float,
        **kwargs: Any,
    ) -> bool:
        """Determine if IDK response should be triggered.

        Args:
            query: User query
            context: Available context/sources
            confidence: Current confidence score
            **kwargs: Additional context

        Returns:
            True if system should respond with IDK
        """
        ...

    async def generate_idk_response(
        self,
        query: str,
        reason: str,
        *,
        language: str = "en",
        **kwargs: Any,
    ) -> str:
        """Generate appropriate IDK response.

        Args:
            query: Original query
            reason: Why IDK was triggered
            language: Response language code
            **kwargs: Additional options

        Returns:
            User-friendly IDK message
        """
        ...


@runtime_checkable
class TracerProtocol(Protocol):
    """Protocol for observability and tracing.

    Provides hooks for logging, tracing, and monitoring
    the GoT processing pipeline.

    Required methods:
        span: Create a traced span
        log: Log an event
        set_attribute: Set span attribute

    Example:
        >>> class LangfuseTracer:
        ...     def span(self, name: str) -> ContextManager:
        ...         return langfuse.trace(name=name)
    """

    def span(
        self,
        name: str,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> Any:
        """Create a traced span/segment.

        Args:
            name: Span name
            metadata: Optional span metadata

        Returns:
            Context manager for the span
        """
        ...

    def log(
        self,
        event: str,
        *,
        level: str = "info",
        data: dict[str, Any] | None = None,
    ) -> None:
        """Log an event within current trace.

        Args:
            event: Event name/message
            level: Log level (debug/info/warn/error)
            data: Optional event data
        """
        ...

    def set_attribute(self, key: str, value: Any) -> None:
        """Set attribute on current span.

        Args:
            key: Attribute key
            value: Attribute value
        """
        ...


class NullTracer:
    """No-op tracer implementation.

    Used when no tracing is configured. All methods
    are no-ops that don't affect execution.

    Example:
        >>> tracer = NullTracer()
        >>> with tracer.span("test"):
        ...     tracer.log("event", data={"key": "value"})
    """

    def span(
        self,
        name: str,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> "NullSpan":
        """Return a no-op span context manager."""
        return NullSpan()

    def log(
        self,
        event: str,
        *,
        level: str = "info",
        data: dict[str, Any] | None = None,
    ) -> None:
        """No-op log method."""
        pass

    def set_attribute(self, key: str, value: Any) -> None:
        """No-op attribute setter."""
        pass


class NullSpan:
    """No-op span context manager."""

    def __enter__(self) -> "NullSpan":
        """Enter span context."""
        return self

    def __exit__(self, *args: Any) -> None:
        """Exit span context."""
        pass

    async def __aenter__(self) -> "NullSpan":
        """Enter async span context."""
        return self

    async def __aexit__(self, *args: Any) -> None:
        """Exit async span context."""
        pass


@dataclass
class GoTConfig:
    """Configuration for Graph of Thoughts processing.

    Contains all tunable parameters for the GoT pipeline,
    with sensible defaults for most use cases.

    Attributes:
        num_variations: Number of query variations to generate
        max_paths: Maximum parallel paths to explore
        min_confidence: Minimum confidence for valid response
        idk_threshold: Confidence below which IDK triggers
        aggregation_strategy: How to combine path responses
        enable_tracing: Whether to enable observability
        timeout_seconds: Maximum processing time
        variation_types: Which variation types to use

    Example:
        >>> config = GoTConfig(
        ...     num_variations=5,
        ...     min_confidence=0.7,
        ...     enable_tracing=True
        ... )
    """

    # Path generation
    num_variations: int = 5
    max_paths: int = 10
    variation_types: list[str] = field(default_factory=lambda: [
        "technical_dive",
        "conceptual_overview",
        "practical_application",
        "security_focused",
    ])

    # Scoring thresholds
    min_confidence: float = 0.6
    idk_threshold: float = 0.4
    high_quality_threshold: float = 0.7

    # Aggregation
    aggregation_strategy: str = "weighted_average"
    min_paths_for_aggregation: int = 2

    # Performance
    timeout_seconds: float = 30.0
    max_retries: int = 2
    parallel_execution: bool = True

    # Observability
    enable_tracing: bool = True
    log_level: str = "info"

    # LLM parameters
    generation_temperature: float = 0.7
    scoring_temperature: float = 0.3
    max_tokens: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "num_variations": self.num_variations,
            "max_paths": self.max_paths,
            "variation_types": self.variation_types,
            "min_confidence": self.min_confidence,
            "idk_threshold": self.idk_threshold,
            "high_quality_threshold": self.high_quality_threshold,
            "aggregation_strategy": self.aggregation_strategy,
            "min_paths_for_aggregation": self.min_paths_for_aggregation,
            "timeout_seconds": self.timeout_seconds,
            "max_retries": self.max_retries,
            "parallel_execution": self.parallel_execution,
            "enable_tracing": self.enable_tracing,
            "log_level": self.log_level,
            "generation_temperature": self.generation_temperature,
            "scoring_temperature": self.scoring_temperature,
            "max_tokens": self.max_tokens,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GoTConfig":
        """Create from dictionary."""
        return cls(**{
            k: v for k, v in data.items()
            if k in cls.__dataclass_fields__
        })
