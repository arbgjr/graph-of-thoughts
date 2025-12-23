"""Unit tests for models module."""

import pytest
from graph_of_thoughts.models import (
    QueryVariationType,
    QueryVariation,
    GoTPath,
    GoTResult,
)


class TestQueryVariationType:
    """Tests for QueryVariationType enum."""

    def test_all_types_exist(self):
        """Test all expected types are defined."""
        expected = [
            "ORIGINAL", "TECHNICAL_DIVE", "CONCEPTUAL_OVERVIEW",
            "PRACTICAL_APPLICATION", "EDGE_CASE_EXPLORATION",
            "HISTORICAL_CONTEXT", "COMPARATIVE_ANALYSIS",
            "SECURITY_FOCUSED", "PERFORMANCE_FOCUSED", "TROUBLESHOOTING",
        ]
        for name in expected:
            assert hasattr(QueryVariationType, name)

    def test_str_representation(self):
        """Test string representation is human-readable."""
        assert str(QueryVariationType.TECHNICAL_DIVE) == "Technical Dive"
        assert str(QueryVariationType.ORIGINAL) == "Original"


class TestQueryVariation:
    """Tests for QueryVariation dataclass."""

    def test_creation(self):
        """Test basic creation."""
        var = QueryVariation(
            variation_type=QueryVariationType.TECHNICAL_DIVE,
            query="What is OAuth2?",
            rationale="Focus on technical details",
        )
        assert var.variation_type == QueryVariationType.TECHNICAL_DIVE
        assert var.query == "What is OAuth2?"
        assert var.rationale == "Focus on technical details"
        assert var.metadata == {}

    def test_to_dict(self):
        """Test dictionary conversion."""
        var = QueryVariation(
            variation_type=QueryVariationType.SECURITY_FOCUSED,
            query="Security risks?",
            rationale="Analyze risks",
        )
        data = var.to_dict()
        
        assert data["variation_type"] == "security_focused"
        assert data["query"] == "Security risks?"
        assert data["rationale"] == "Analyze risks"

    def test_from_dict(self):
        """Test creation from dictionary."""
        data = {
            "variation_type": "technical_dive",
            "query": "How it works?",
            "rationale": "Technical focus",
        }
        var = QueryVariation.from_dict(data)
        
        assert var.variation_type == QueryVariationType.TECHNICAL_DIVE
        assert var.query == "How it works?"


class TestGoTPath:
    """Tests for GoTPath dataclass."""

    @pytest.fixture
    def sample_variation(self):
        return QueryVariation(
            variation_type=QueryVariationType.ORIGINAL,
            query="Test query",
            rationale="Test",
        )

    def test_creation(self, sample_variation):
        """Test basic creation."""
        path = GoTPath(
            path_id="path_001",
            variation=sample_variation,
            response="Test response",
            score=0.85,
        )
        assert path.path_id == "path_001"
        assert path.score == 0.85
        assert path.is_high_quality is True

    def test_is_high_quality_threshold(self, sample_variation):
        """Test quality threshold check."""
        low_path = GoTPath(
            path_id="low",
            variation=sample_variation,
            response="Low quality",
            score=0.5,
        )
        high_path = GoTPath(
            path_id="high",
            variation=sample_variation,
            response="High quality",
            score=0.9,
        )
        
        assert low_path.is_high_quality is False
        assert high_path.is_high_quality is True

    def test_to_dict_from_dict(self, sample_variation):
        """Test round-trip conversion."""
        path = GoTPath(
            path_id="path_001",
            variation=sample_variation,
            response="Response",
            score=0.8,
            sources=["doc1", "doc2"],
        )
        data = path.to_dict()
        restored = GoTPath.from_dict(data)
        
        assert restored.path_id == path.path_id
        assert restored.score == path.score
        assert restored.sources == path.sources


class TestGoTResult:
    """Tests for GoTResult dataclass."""

    @pytest.fixture
    def sample_paths(self):
        var = QueryVariation(
            variation_type=QueryVariationType.ORIGINAL,
            query="Test",
            rationale="Test",
        )
        return [
            GoTPath("p1", var, "Response 1", 0.9, ["src1"]),
            GoTPath("p2", var, "Response 2", 0.7, ["src2"]),
        ]

    def test_creation(self, sample_paths):
        """Test basic creation."""
        result = GoTResult(
            query="Original query",
            final_response="Final answer",
            confidence=0.85,
            paths=sample_paths,
            selected_paths=[sample_paths[0]],
        )
        
        assert result.query == "Original query"
        assert result.confidence == 0.85
        assert result.path_count == 2
        assert result.selected_count == 1

    def test_average_path_score(self, sample_paths):
        """Test average score calculation."""
        result = GoTResult(
            query="Test",
            final_response="Answer",
            confidence=0.8,
            paths=sample_paths,
        )
        
        assert result.average_path_score == 0.8  # (0.9 + 0.7) / 2

    def test_get_sources(self, sample_paths):
        """Test source aggregation."""
        result = GoTResult(
            query="Test",
            final_response="Answer",
            confidence=0.8,
            paths=sample_paths,
            selected_paths=sample_paths,
        )
        sources = result.get_sources()
        
        assert "src1" in sources
        assert "src2" in sources

    def test_empty_result(self):
        """Test empty result handling."""
        result = GoTResult(
            query="Test",
            final_response="",
            confidence=0.0,
        )
        
        assert result.path_count == 0
        assert result.average_path_score == 0.0
        assert result.get_sources() == []
