"""Graph of Thoughts (GoT) - Multi-path reasoning framework.

This package implements the Graph of Thoughts pattern for enhanced
AI responses, exploring multiple reasoning paths and aggregating results.

Components:
    - GraphOfThoughtsService: Main orchestrator
    - QueryVariationGenerator: Creates query variations
    - PathScorer: Evaluates path quality using Self-RAG
    - ResponseAggregator: Combines candidate responses

Example:
    >>> from graph_of_thoughts import GraphOfThoughtsService
    >>> got = GraphOfThoughtsService(llm=my_llm, rag=my_rag)
    >>> result = await got.process("How does OAuth2 work?")
"""

__version__ = "1.0.0"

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
)
from graph_of_thoughts.aggregator import (
    ResponseAggregator,
)
from graph_of_thoughts.path_scorer import PathScorer
from graph_of_thoughts.query_variation import QueryVariationGenerator
from graph_of_thoughts.got_service import (
    GraphOfThoughtsService,
)

__all__ = [
    # Version
    "__version__",
    # Main service
    "GraphOfThoughtsService",
    # Sub-components
    "QueryVariationGenerator",
    "PathScorer",
    "ResponseAggregator",
    # Models
    "GoTPath",
    "GoTResult",
    "QueryVariation",
    "QueryVariationType",
    # Protocols
    "LLMProtocol",
    "RAGProtocol",
    "IDKProtocol",
    "TracerProtocol",
    "GoTConfig",
]
