"""Unit tests for path scorer."""

import pytest
from graph_of_thoughts.models import (
    QueryVariationType,
    QueryVariation,
    GoTPath,
)
from graph_of_thoughts.protocols import GoTConfig, TracerProtocol
from graph_of_thoughts.path_scorer import PathScorer


class MockTracer:
    """Mock tracer for testing."""

    def __init__(self):
        self.events = []

    def trace(self, event: str, data: dict = None):
        self.events.append({"event": event, "data": data or {}})


class TestPathScorer:
    """Tests for PathScorer."""

    @pytest.fixture
    def config(self):
        return GoTConfig(
            min_path_score=0.6,
            max_variations=5,
        )

    @pytest.fixture
    def tracer(self):
        return MockTracer()

    @pytest.fixture
    def scorer(self, config, tracer):
        return PathScorer(config=config, tracer=tracer)

    @pytest.fixture
    def sample_paths(self):
        variations = [
            QueryVariation(QueryVariationType.ORIGINAL, "Query 1", "Original"),
            QueryVariation(QueryVariationType.TECHNICAL_DIVE, "Query 2", "Tech"),
            QueryVariation(QueryVariationType.SECURITY_FOCUSED, "Query 3", "Sec"),
        ]
        return [
            GoTPath("p1", variations[0], "Response with sources", 0.0, ["src1", "src2"]),
            GoTPath("p2", variations[1], "Short", 0.0, []),
            GoTPath("p3", variations[2], "Medium length response here", 0.0, ["src3"]),
        ]

    @pytest.mark.asyncio
    async def test_score_paths(self, scorer, sample_paths):
        """Test basic path scoring."""
        scored = await scorer.score_paths(
            paths=sample_paths,
            original_query="Test query",
        )

        assert len(scored) == len(sample_paths)
        assert all(isinstance(p, GoTPath) for p in scored)
        assert all(0.0 <= p.score <= 1.0 for p in scored)

    @pytest.mark.asyncio
    async def test_scores_are_different(self, scorer, sample_paths):
        """Test that different paths get different scores."""
        scored = await scorer.score_paths(
            paths=sample_paths,
            original_query="Test query",
        )

        scores = [p.score for p in scored]
        # At least some scores should differ
        assert len(set(scores)) > 1

    @pytest.mark.asyncio
    async def test_source_count_impacts_score(self, scorer):
        """Test that paths with more sources score higher."""
        var = QueryVariation(QueryVariationType.ORIGINAL, "Query", "Test")
        
        path_no_sources = GoTPath("p1", var, "Same response text", 0.0, [])
        path_with_sources = GoTPath("p2", var, "Same response text", 0.0, ["s1", "s2", "s3"])

        scored = await scorer.score_paths(
            paths=[path_no_sources, path_with_sources],
            original_query="Query",
        )

        scored_dict = {p.path_id: p for p in scored}
        assert scored_dict["p2"].score > scored_dict["p1"].score

    @pytest.mark.asyncio
    async def test_response_length_impacts_score(self, scorer):
        """Test that response length impacts score."""
        var = QueryVariation(QueryVariationType.ORIGINAL, "Query", "Test")
        
        short_path = GoTPath("p1", var, "Short", 0.0, ["src"])
        long_path = GoTPath("p2", var, "This is a much longer and more detailed response", 0.0, ["src"])

        scored = await scorer.score_paths(
            paths=[short_path, long_path],
            original_query="Query",
        )

        scored_dict = {p.path_id: p for p in scored}
        assert scored_dict["p2"].score >= scored_dict["p1"].score

    @pytest.mark.asyncio
    async def test_empty_paths_list(self, scorer):
        """Test handling of empty paths list."""
        scored = await scorer.score_paths(
            paths=[],
            original_query="Test",
        )

        assert scored == []

    @pytest.mark.asyncio
    async def test_tracer_is_called(self, scorer, sample_paths, tracer):
        """Test that tracer receives events."""
        await scorer.score_paths(
            paths=sample_paths,
            original_query="Test",
        )

        # Should have traced scoring events
        assert len(tracer.events) > 0


class TestPathScorerWeights:
    """Tests for scoring weight adjustments."""

    @pytest.fixture
    def high_quality_path(self):
        var = QueryVariation(QueryVariationType.ORIGINAL, "Query", "Test")
        return GoTPath(
            "hq",
            var,
            "This is a comprehensive, detailed response that covers the topic thoroughly with examples.",
            0.0,
            ["source1", "source2", "source3"],
            ["Step 1: Analyze", "Step 2: Evaluate", "Step 3: Conclude"],
        )

    @pytest.fixture
    def low_quality_path(self):
        var = QueryVariation(QueryVariationType.ORIGINAL, "Query", "Test")
        return GoTPath("lq", var, "IDK", 0.0, [])

    @pytest.mark.asyncio
    async def test_high_quality_scores_higher(self, high_quality_path, low_quality_path):
        """Test that high quality paths score significantly higher."""
        config = GoTConfig(min_path_score=0.5)
        scorer = PathScorer(config=config)

        scored = await scorer.score_paths(
            paths=[high_quality_path, low_quality_path],
            original_query="Query",
        )

        scored_dict = {p.path_id: p for p in scored}
        score_diff = scored_dict["hq"].score - scored_dict["lq"].score
        assert score_diff > 0.2  # Significant difference
