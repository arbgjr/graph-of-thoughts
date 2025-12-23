# Graph of Thoughts

Multi-path reasoning library for LLM applications. Implements the Graph of Thoughts paradigm with query variation, parallel exploration, Self-RAG scoring, and response aggregation.

## Features

- **Query Variation**: Generate multiple perspectives on a question
- **Parallel Path Exploration**: Explore reasoning paths concurrently
- **Self-RAG Scoring**: Evaluate paths using relevance, groundedness, coherence
- **Response Aggregation**: Combine paths using weighted average, consensus, or best-path
- **IDK Integration**: Detect when to say "I don't know"
- **Protocol-Based**: Clean dependency injection via Python Protocols

## Installation

```bash
pip install graph-of-thoughts
```

## Quick Start

```python
from graph_of_thoughts import GraphOfThoughtsService, GoTConfig

# Initialize with your LLM provider
got = GraphOfThoughtsService(
    llm=your_llm,      # Implements LLMProtocol
    rag=your_rag,      # Optional: Implements RAGProtocol
    config=GoTConfig(
        num_variations=5,
        parallel_execution=True,
    ),
)

# Process a query
result = await got.process("How does OAuth2 authorization work?")
print(result.final_response)
print(f"Confidence: {result.confidence:.2f}")
```

## Core Components

### GraphOfThoughtsService

Main orchestrator coordinating the full pipeline:

```python
from graph_of_thoughts import GraphOfThoughtsService

service = GraphOfThoughtsService(
    llm=my_llm,
    rag=my_rag,           # Optional
    idk=my_idk,           # Optional
    config=GoTConfig(),
    tracer=my_tracer,     # Optional
)

result = await service.process(query)
```

### QueryVariationGenerator

Generates diverse query perspectives:

```python
from graph_of_thoughts import QueryVariationGenerator, QueryVariationType

generator = QueryVariationGenerator(llm=my_llm)
variations = await generator.generate(
    "What is OAuth2?",
    types=[
        QueryVariationType.TECHNICAL_DIVE,
        QueryVariationType.PRACTICAL_APPLICATION,
    ],
)
```

### PathScorer

Evaluates paths using Self-RAG principles:

```python
from graph_of_thoughts import PathScorer

scorer = PathScorer(llm=my_llm, rag=my_rag)
scored_paths = await scorer.score_paths(paths)

for path in scored_paths:
    print(f"Path {path.path_id}: {path.score:.2f}")
```

### ResponseAggregator

Combines multiple paths into final response:

```python
from graph_of_thoughts import ResponseAggregator

aggregator = ResponseAggregator(llm=my_llm)
result = await aggregator.aggregate(
    paths=scored_paths,
    original_query=query,
)
```

## Configuration

```python
from graph_of_thoughts import GoTConfig

config = GoTConfig(
    num_variations=5,           # Number of query variations
    parallel_execution=True,    # Parallel path exploration
    aggregation_strategy="weighted_average",
    min_score_threshold=0.3,    # Minimum path score
    idk_threshold=0.4,          # IDK trigger threshold
    scoring_temperature=0.1,    # LLM temperature for scoring
    generation_temperature=0.7, # LLM temperature for generation
)
```

## Protocols

Implement these protocols to integrate with your infrastructure:

### LLMProtocol

```python
from typing import Protocol

class LLMProtocol(Protocol):
    async def generate(
        self,
        prompt: str,
        *,
        temperature: float = 0.7,
        max_tokens: int | None = None,
    ) -> str: ...

    async def generate_structured(
        self,
        prompt: str,
        schema: dict,
        *,
        temperature: float = 0.1,
    ) -> dict: ...
```

### RAGProtocol

```python
class RAGProtocol(Protocol):
    async def search(
        self,
        query: str,
        k: int = 5,
    ) -> list[dict]: ...

    async def get_context(
        self,
        query: str,
        max_tokens: int = 2000,
    ) -> str: ...
```

### IDKProtocol

```python
class IDKProtocol(Protocol):
    async def should_trigger_idk(
        self,
        query: str,
        context: str,
        confidence: float,
    ) -> bool: ...

    async def generate_idk_response(
        self,
        query: str,
        reason: str | None = None,
    ) -> str: ...
```

## Data Models

### GoTResult

```python
@dataclass
class GoTResult:
    query: str              # Original query
    final_response: str     # Aggregated response
    confidence: float       # 0.0 to 1.0
    paths: list[GoTPath]    # All explored paths
    selected_paths: list[GoTPath]  # Paths used in aggregation
    metadata: dict[str, Any]
```

### GoTPath

```python
@dataclass
class GoTPath:
    path_id: str
    variation: QueryVariation
    response: str
    score: float            # 0.0 to 1.0
    sources: list[str]
    metadata: dict[str, Any]
```

## Query Variation Types

- `ORIGINAL` - Original query unchanged
- `TECHNICAL_DIVE` - Deep technical details
- `CONCEPTUAL_OVERVIEW` - High-level concepts
- `PRACTICAL_APPLICATION` - Real-world usage
- `EDGE_CASE_EXPLORATION` - Edge cases and exceptions
- `HISTORICAL_CONTEXT` - Evolution and background
- `COMPARATIVE_ANALYSIS` - Comparisons with alternatives
- `SECURITY_FOCUSED` - Security implications
- `PERFORMANCE_FOCUSED` - Performance considerations
- `TROUBLESHOOTING` - Common issues and solutions

## Development

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run tests
pytest tests/ -v

# Type checking
mypy src/

# Linting
ruff check src/
```

## License

MIT License - see [LICENSE](LICENSE) for details.
