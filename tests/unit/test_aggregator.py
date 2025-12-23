"""Unit tests for response aggregator."""

import pytest
from graph_of_thoughts.models import (
    QueryVariationType,
    QueryVariation,
    GoTPath,
    GoTResult,
)
from graph_of_thoughts.protocols import LLMProtocol, GoTConfig
from graph_of_thoughts.aggregator import ResponseAggregator


class MockLLM:
    """Mock LLM for testing."""

    async def generate(self, prompt: str, **kwargs) -> str:
        return "Aggregated response based on multiple perspectives."


class TestResponseAggregator:
    """Tests for ResponseAggregator."""

    @pytest.fixture
    def mock_llm(self):
        return MockLLM()

    @pytest.fixture
    def config(self):
        return GoTConfig(
            min_path_score=0.6,
            max_variations=5,
        )

    @pytest.fixture
    def aggregator(self, mock_llm, config):
        return ResponseAggregator(llm=mock_llm, config=config)

    @pytest.fixture
    def sample_paths(self):
        variations = [
            QueryVariation(QueryVariationType.ORIGINAL, "What is OAuth?", "Original"),
            QueryVariation(QueryVariationType.TECHNICAL_DIVE, "OAuth implementation details?", "Tech"),
            QueryVariation(QueryVariationType.SECURITY_FOCUSED, "OAuth security risks?", "Sec"),
        ]
        return [
            GoTPath("p1", variations[0], "OAuth is an authorization framework.", 0.9, ["rfc6749"]),
            GoTPath("p2", variations[1], "OAuth uses tokens and flows.", 0.85, ["oauth.net"]),
            GoTPath("p3", variations[2], "Token theft is a risk.", 0.7, ["owasp"]),
        ]

    @pytest.mark.asyncio
    async def test_aggregate_responses(self, aggregator, sample_paths):
        """Test basic response aggregation."""
        result = await aggregator.aggregate(
            original_query="What is OAuth?",
            paths=sample_paths,
        )

        assert isinstance(result, GoTResult)
        assert result.query == "What is OAuth?"
        assert len(result.final_response) > 0
        assert 0.0 <= result.confidence <= 1.0

    @pytest.mark.asyncio
    async def test_selects_high_quality_paths(self, aggregator, sample_paths):
        """Test that high quality paths are selected."""
        result = await aggregator.aggregate(
            original_query="What is OAuth?",
            paths=sample_paths,
        )

        # Should select paths above threshold
        assert len(result.selected_paths) > 0
        assert all(p.score >= 0.6 for p in result.selected_paths)

    @pytest.mark.asyncio
    async def test_includes_all_paths_in_result(self, aggregator, sample_paths):
        """Test that all paths are included in result."""
        result = await aggregator.aggregate(
            original_query="What is OAuth?",
            paths=sample_paths,
        )

        assert result.path_count == len(sample_paths)

    @pytest.mark.asyncio
    async def test_empty_paths_returns_empty_result(self, aggregator):
        """Test handling of empty paths."""
        result = await aggregator.aggregate(
            original_query="Test query",
            paths=[],
        )

        assert result.final_response == ""
        assert result.confidence == 0.0
        assert result.path_count == 0

    @pytest.mark.asyncio
    async def test_single_path(self, aggregator):
        """Test aggregation with single path."""
        var = QueryVariation(QueryVariationType.ORIGINAL, "Single query", "Test")
        path = GoTPath("p1", var, "Single response", 0.8, ["src"])

        result = await aggregator.aggregate(
            original_query="Single query",
            paths=[path],
        )

        assert result.path_count == 1
        assert len(result.final_response) > 0

    @pytest.mark.asyncio
    async def test_confidence_calculation(self, aggregator, sample_paths):
        """Test confidence is calculated correctly."""
        result = await aggregator.aggregate(
            original_query="What is OAuth?",
            paths=sample_paths,
        )

        # Confidence should reflect path quality
        expected_avg = sum(p.score for p in sample_paths) / len(sample_paths)
        assert abs(result.confidence - expected_avg) < 0.3  # Reasonable range


class TestResponseAggregatorEdgeCases:
    """Edge case tests for ResponseAggregator."""

    @pytest.mark.asyncio
    async def test_all_low_quality_paths(self):
        """Test when all paths are below threshold."""
        class MockLLM:
            async def generate(self, prompt: str, **kwargs) -> str:
                return "Low confidence response"

        config = GoTConfig(min_path_score=0.9)  # High threshold
        aggregator = ResponseAggregator(llm=MockLLM(), config=config)

        var = QueryVariation(QueryVariationType.ORIGINAL, "Query", "Test")
        paths = [
            GoTPath("p1", var, "Response 1", 0.3, []),
            GoTPath("p2", var, "Response 2", 0.4, []),
        ]

        result = await aggregator.aggregate(
            original_query="Query",
            paths=paths,
        )

        # Should still produce result, but with low confidence
        assert result.confidence < 0.9

    @pytest.mark.asyncio
    async def test_llm_error_handling(self):
        """Test graceful handling of LLM errors."""
        class FailingLLM:
            async def generate(self, prompt: str, **kwargs) -> str:
                raise Exception("LLM error")

        aggregator = ResponseAggregator(llm=FailingLLM(), config=GoTConfig())
        var = QueryVariation(QueryVariationType.ORIGINAL, "Query", "Test")
        path = GoTPath("p1", var, "Fallback response", 0.8, ["src"])

        result = await aggregator.aggregate(
            original_query="Query",
            paths=[path],
        )

        # Should fallback to best path response
        assert len(result.final_response) > 0

    @pytest.mark.asyncio
    async def test_sources_aggregation(self):
        """Test that sources are properly aggregated."""
        class MockLLM:
            async def generate(self, prompt: str, **kwargs) -> str:
                return "Response"

        aggregator = ResponseAggregator(llm=MockLLM(), config=GoTConfig())
        var = QueryVariation(QueryVariationType.ORIGINAL, "Query", "Test")
        paths = [
            GoTPath("p1", var, "R1", 0.9, ["src1", "src2"]),
            GoTPath("p2", var, "R2", 0.8, ["src2", "src3"]),
        ]

        result = await aggregator.aggregate(
            original_query="Query",
            paths=paths,
        )

        sources = result.get_sources()
        assert "src1" in sources
        assert "src2" in sources
        assert "src3" in sources
