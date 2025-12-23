"""Unit tests for Graph of Thoughts service."""

import pytest
from graph_of_thoughts.models import (
    QueryVariationType,
    QueryVariation,
    GoTPath,
    GoTResult,
)
from graph_of_thoughts.protocols import (
    LLMProtocol,
    RAGProtocol,
    IDKProtocol,
    TracerProtocol,
    GoTConfig,
)
from graph_of_thoughts.got_service import GraphOfThoughtsService


class MockLLM:
    """Mock LLM for testing."""

    async def generate(self, prompt: str, **kwargs) -> str:
        if "aggregate" in prompt.lower():
            return "Aggregated final response"
        if "variation" in prompt.lower():
            return "Generated query variation"
        return "LLM response"


class MockRAG:
    """Mock RAG for testing."""

    async def query(self, query: str, **kwargs) -> dict:
        return {
            "response": f"RAG response for: {query[:30]}",
            "sources": ["doc1", "doc2"],
            "confidence": 0.8,
        }


class MockIDK:
    """Mock IDK detector for testing."""

    async def detect(self, response: str, **kwargs) -> dict:
        is_idk = "don't know" in response.lower() or len(response) < 10
        return {
            "is_idk": is_idk,
            "confidence": 0.9 if is_idk else 0.1,
        }


class MockTracer:
    """Mock tracer for testing."""

    def __init__(self):
        self.events = []

    def trace(self, event: str, data: dict = None):
        self.events.append({"event": event, "data": data or {}})

    def start_span(self, name: str):
        return self

    def end_span(self):
        pass


class TestGraphOfThoughtsService:
    """Tests for GraphOfThoughtsService."""

    @pytest.fixture
    def mock_llm(self):
        return MockLLM()

    @pytest.fixture
    def mock_rag(self):
        return MockRAG()

    @pytest.fixture
    def mock_idk(self):
        return MockIDK()

    @pytest.fixture
    def mock_tracer(self):
        return MockTracer()

    @pytest.fixture
    def config(self):
        return GoTConfig(
            max_variations=3,
            min_path_score=0.6,
            parallel_paths=True,
        )

    @pytest.fixture
    def service(self, mock_llm, mock_rag, mock_idk, mock_tracer, config):
        return GraphOfThoughtsService(
            llm=mock_llm,
            rag=mock_rag,
            idk_detector=mock_idk,
            tracer=mock_tracer,
            config=config,
        )

    @pytest.mark.asyncio
    async def test_process_query(self, service):
        """Test basic query processing."""
        result = await service.process(
            query="What is OAuth2 and how does it work?",
        )

        assert isinstance(result, GoTResult)
        assert result.query == "What is OAuth2 and how does it work?"
        assert len(result.final_response) > 0

    @pytest.mark.asyncio
    async def test_creates_paths(self, service):
        """Test that paths are created."""
        result = await service.process(
            query="Explain microservices architecture",
        )

        assert result.path_count > 0
        assert all(isinstance(p, GoTPath) for p in result.paths)

    @pytest.mark.asyncio
    async def test_scores_paths(self, service):
        """Test that paths are scored."""
        result = await service.process(
            query="How to implement caching?",
        )

        assert all(0.0 <= p.score <= 1.0 for p in result.paths)

    @pytest.mark.asyncio
    async def test_selects_quality_paths(self, service):
        """Test that quality paths are selected."""
        result = await service.process(
            query="Database optimization techniques",
        )

        if result.selected_paths:
            assert all(p.score >= 0.6 for p in result.selected_paths)

    @pytest.mark.asyncio
    async def test_includes_sources(self, service):
        """Test that sources are included."""
        result = await service.process(
            query="RESTful API best practices",
        )

        sources = result.get_sources()
        assert len(sources) > 0

    @pytest.mark.asyncio
    async def test_confidence_calculated(self, service):
        """Test confidence calculation."""
        result = await service.process(
            query="Container orchestration basics",
        )

        assert 0.0 <= result.confidence <= 1.0

    @pytest.mark.asyncio
    async def test_custom_variation_types(self, service):
        """Test with specific variation types."""
        result = await service.process(
            query="Security best practices",
            variation_types=[
                QueryVariationType.SECURITY_FOCUSED,
                QueryVariationType.TROUBLESHOOTING,
            ],
        )

        # Should have variations of specified types
        variation_types = {p.variation.variation_type for p in result.paths}
        assert QueryVariationType.ORIGINAL in variation_types

    @pytest.mark.asyncio
    async def test_tracing(self, service, mock_tracer):
        """Test that tracing occurs."""
        await service.process(
            query="Test query for tracing",
        )

        assert len(mock_tracer.events) > 0


class TestGraphOfThoughtsServiceEdgeCases:
    """Edge case tests for GraphOfThoughtsService."""

    @pytest.mark.asyncio
    async def test_empty_query(self):
        """Test handling of empty query."""
        service = GraphOfThoughtsService(
            llm=MockLLM(),
            rag=MockRAG(),
            config=GoTConfig(),
        )

        result = await service.process(query="")

        # Should handle gracefully
        assert isinstance(result, GoTResult)

    @pytest.mark.asyncio
    async def test_rag_error_handling(self):
        """Test graceful handling of RAG errors."""
        class FailingRAG:
            async def query(self, query: str, **kwargs) -> dict:
                raise Exception("RAG unavailable")

        service = GraphOfThoughtsService(
            llm=MockLLM(),
            rag=FailingRAG(),
            config=GoTConfig(),
        )

        # Should not raise
        result = await service.process(
            query="Test query",
        )

        assert isinstance(result, GoTResult)

    @pytest.mark.asyncio
    async def test_without_optional_components(self):
        """Test service without optional components."""
        service = GraphOfThoughtsService(
            llm=MockLLM(),
            rag=MockRAG(),
            config=GoTConfig(),
        )

        result = await service.process(
            query="Test without IDK and tracer",
        )

        assert isinstance(result, GoTResult)
        assert len(result.final_response) > 0


class TestGraphOfThoughtsServiceIntegration:
    """Integration-style tests for full workflow."""

    @pytest.mark.asyncio
    async def test_full_workflow(self):
        """Test complete Graph of Thoughts workflow."""
        config = GoTConfig(
            max_variations=2,
            min_path_score=0.5,
            parallel_paths=True,
        )

        service = GraphOfThoughtsService(
            llm=MockLLM(),
            rag=MockRAG(),
            idk_detector=MockIDK(),
            tracer=MockTracer(),
            config=config,
        )

        result = await service.process(
            query="Explain the differences between SQL and NoSQL databases",
            variation_types=[
                QueryVariationType.TECHNICAL_DIVE,
                QueryVariationType.PRACTICAL_APPLICATION,
            ],
        )

        # Verify complete result structure
        assert result.query == "Explain the differences between SQL and NoSQL databases"
        assert result.path_count >= 1
        assert result.final_response != ""
        assert result.confidence > 0.0

        # Verify sources are aggregated
        sources = result.get_sources()
        assert isinstance(sources, list)
