"""Unit tests for query variation generator."""

import pytest
from graph_of_thoughts.models import QueryVariationType, QueryVariation
from graph_of_thoughts.protocols import LLMProtocol, GoTConfig
from graph_of_thoughts.query_variation import QueryVariationGenerator


class MockLLM:
    """Mock LLM for testing."""

    async def generate(self, prompt: str, **kwargs) -> str:
        # Simulate LLM response based on prompt content
        if "technical_dive" in prompt.lower() or "technical" in prompt.lower():
            return "What are the technical implementation details?"
        return "Generated variation"


class TestQueryVariationGenerator:
    """Tests for QueryVariationGenerator."""

    @pytest.fixture
    def mock_llm(self):
        return MockLLM()

    @pytest.fixture
    def config(self):
        return GoTConfig(
            max_variations=3,
            min_path_score=0.7,
        )

    @pytest.fixture
    def generator(self, mock_llm, config):
        return QueryVariationGenerator(llm=mock_llm, config=config)

    @pytest.mark.asyncio
    async def test_generate_variations(self, generator):
        """Test generating query variations."""
        variations = await generator.generate_variations(
            query="How does OAuth2 work?",
            variation_types=[
                QueryVariationType.TECHNICAL_DIVE,
                QueryVariationType.SECURITY_FOCUSED,
            ],
        )

        assert len(variations) >= 1
        assert all(isinstance(v, QueryVariation) for v in variations)

    @pytest.mark.asyncio
    async def test_includes_original(self, generator):
        """Test that original query is always included."""
        variations = await generator.generate_variations(
            query="Test query",
            variation_types=[QueryVariationType.TECHNICAL_DIVE],
        )

        original = next(
            (v for v in variations if v.variation_type == QueryVariationType.ORIGINAL),
            None,
        )
        assert original is not None
        assert original.query == "Test query"

    @pytest.mark.asyncio
    async def test_respects_max_variations(self, mock_llm):
        """Test that max_variations is respected."""
        config = GoTConfig(max_variations=2)
        generator = QueryVariationGenerator(llm=mock_llm, config=config)

        variations = await generator.generate_variations(
            query="Test",
            variation_types=[
                QueryVariationType.TECHNICAL_DIVE,
                QueryVariationType.SECURITY_FOCUSED,
                QueryVariationType.PERFORMANCE_FOCUSED,
                QueryVariationType.TROUBLESHOOTING,
            ],
        )

        # Max 2 + original = 3 max
        assert len(variations) <= 3

    def test_get_variation_prompt(self, generator):
        """Test prompt generation for variation types."""
        prompt = generator._get_variation_prompt(
            query="How does caching work?",
            variation_type=QueryVariationType.PERFORMANCE_FOCUSED,
        )

        assert "caching" in prompt.lower() or "query" in prompt.lower()
        assert len(prompt) > 0

    @pytest.mark.asyncio
    async def test_empty_variation_types(self, generator):
        """Test with empty variation types list."""
        variations = await generator.generate_variations(
            query="Test query",
            variation_types=[],
        )

        # Should still include original
        assert len(variations) == 1
        assert variations[0].variation_type == QueryVariationType.ORIGINAL


class TestQueryVariationGeneratorEdgeCases:
    """Edge case tests for QueryVariationGenerator."""

    @pytest.mark.asyncio
    async def test_handles_llm_error_gracefully(self):
        """Test graceful handling of LLM errors."""
        class FailingLLM:
            async def generate(self, prompt: str, **kwargs) -> str:
                raise Exception("LLM unavailable")

        generator = QueryVariationGenerator(
            llm=FailingLLM(),
            config=GoTConfig(),
        )

        # Should not raise, just return original
        variations = await generator.generate_variations(
            query="Test",
            variation_types=[QueryVariationType.TECHNICAL_DIVE],
        )

        assert len(variations) >= 1
        # At minimum, original should be present
        assert any(v.variation_type == QueryVariationType.ORIGINAL for v in variations)
