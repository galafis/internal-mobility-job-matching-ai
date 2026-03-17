"""Tests for the structured feature scorer."""

from __future__ import annotations

import pytest

from src.matching.features import (
    LEVEL_ORDER,
    RELATED_DEPARTMENTS,
    FeatureScores,
    StructuredScorer,
)


class TestStructuredScorer:
    """Tests for StructuredScorer."""

    @pytest.fixture
    def scorer(self) -> StructuredScorer:
        return StructuredScorer()

    def test_score_returns_feature_scores(
        self, scorer: StructuredScorer,
    ) -> None:
        result = scorer.score(
            employee_skills={"Python", "SQL", "AWS"},
            job_required_skills={"Python", "SQL", "Docker"},
            job_preferred_skills={"AWS", "Kubernetes"},
            employee_level="Senior",
            job_level="Senior",
            employee_dept="Engineering",
            job_dept="Engineering",
            employee_tenure=5.0,
            job_min_tenure=2.0,
            performance_rating=4.0,
        )
        assert isinstance(result, FeatureScores)

    def test_perfect_skill_overlap(
        self, scorer: StructuredScorer,
    ) -> None:
        result = scorer.score(
            employee_skills={"Python", "SQL", "Docker"},
            job_required_skills={"Python", "SQL", "Docker"},
            job_preferred_skills=set(),
            employee_level="Mid",
            job_level="Mid",
            employee_dept="Engineering",
            job_dept="Engineering",
            employee_tenure=3.0,
            job_min_tenure=1.0,
            performance_rating=4.0,
        )
        assert result.skill_overlap == 0.7  # 1.0 * 0.7 + 0.0 * 0.3

    def test_no_skill_overlap(
        self, scorer: StructuredScorer,
    ) -> None:
        result = scorer.score(
            employee_skills={"Figma", "UX Design"},
            job_required_skills={"Python", "SQL"},
            job_preferred_skills={"Docker"},
            employee_level="Mid",
            job_level="Mid",
            employee_dept="Design",
            job_dept="Engineering",
            employee_tenure=2.0,
            job_min_tenure=1.0,
            performance_rating=3.5,
        )
        assert result.skill_overlap == 0.0

    def test_same_level_compatibility(
        self, scorer: StructuredScorer,
    ) -> None:
        result = scorer.score(
            employee_skills={"Python"},
            job_required_skills={"Python"},
            job_preferred_skills=set(),
            employee_level="Senior",
            job_level="Senior",
            employee_dept="Engineering",
            job_dept="Engineering",
            employee_tenure=5.0,
            job_min_tenure=2.0,
            performance_rating=3.5,
        )
        assert result.level_compatibility == 1.0

    def test_promotion_level_compatibility(
        self, scorer: StructuredScorer,
    ) -> None:
        result = scorer.score(
            employee_skills={"Python"},
            job_required_skills={"Python"},
            job_preferred_skills=set(),
            employee_level="Mid",
            job_level="Senior",
            employee_dept="Engineering",
            job_dept="Engineering",
            employee_tenure=3.0,
            job_min_tenure=1.0,
            performance_rating=3.5,
        )
        assert result.level_compatibility == 0.85

    def test_same_department_affinity(
        self, scorer: StructuredScorer,
    ) -> None:
        result = scorer.score(
            employee_skills={"Python"},
            job_required_skills={"Python"},
            job_preferred_skills=set(),
            employee_level="Mid",
            job_level="Mid",
            employee_dept="Engineering",
            job_dept="Engineering",
            employee_tenure=3.0,
            job_min_tenure=1.0,
            performance_rating=3.5,
        )
        assert result.department_affinity == 1.0

    def test_related_department_affinity(
        self, scorer: StructuredScorer,
    ) -> None:
        result = scorer.score(
            employee_skills={"Python"},
            job_required_skills={"Python"},
            job_preferred_skills=set(),
            employee_level="Mid",
            job_level="Mid",
            employee_dept="Engineering",
            job_dept="Data Science",
            employee_tenure=3.0,
            job_min_tenure=1.0,
            performance_rating=3.5,
        )
        assert result.department_affinity == 0.6

    def test_unrelated_department_affinity(
        self, scorer: StructuredScorer,
    ) -> None:
        result = scorer.score(
            employee_skills={"Python"},
            job_required_skills={"Python"},
            job_preferred_skills=set(),
            employee_level="Mid",
            job_level="Mid",
            employee_dept="Engineering",
            job_dept="Legal",
            employee_tenure=3.0,
            job_min_tenure=1.0,
            performance_rating=3.5,
        )
        assert result.department_affinity == 0.2

    def test_tenure_fitness_met(
        self, scorer: StructuredScorer,
    ) -> None:
        result = scorer.score(
            employee_skills={"Python"},
            job_required_skills={"Python"},
            job_preferred_skills=set(),
            employee_level="Mid",
            job_level="Mid",
            employee_dept="Engineering",
            job_dept="Engineering",
            employee_tenure=5.0,
            job_min_tenure=2.0,
            performance_rating=3.5,
        )
        assert result.tenure_fitness == 1.0

    def test_tenure_fitness_not_met(
        self, scorer: StructuredScorer,
    ) -> None:
        result = scorer.score(
            employee_skills={"Python"},
            job_required_skills={"Python"},
            job_preferred_skills=set(),
            employee_level="Mid",
            job_level="Mid",
            employee_dept="Engineering",
            job_dept="Engineering",
            employee_tenure=1.0,
            job_min_tenure=3.0,
            performance_rating=3.5,
        )
        assert 0.0 < result.tenure_fitness < 1.0

    def test_performance_bonus_max(
        self, scorer: StructuredScorer,
    ) -> None:
        result = scorer.score(
            employee_skills={"Python"},
            job_required_skills={"Python"},
            job_preferred_skills=set(),
            employee_level="Mid",
            job_level="Mid",
            employee_dept="Engineering",
            job_dept="Engineering",
            employee_tenure=3.0,
            job_min_tenure=1.0,
            performance_rating=5.0,
        )
        assert result.performance_bonus == 1.0

    def test_total_score_range(
        self, scorer: StructuredScorer,
    ) -> None:
        result = scorer.score(
            employee_skills={"Python", "SQL"},
            job_required_skills={"Python", "SQL"},
            job_preferred_skills={"Docker"},
            employee_level="Senior",
            job_level="Senior",
            employee_dept="Engineering",
            job_dept="Engineering",
            employee_tenure=5.0,
            job_min_tenure=2.0,
            performance_rating=4.5,
        )
        assert 0.0 <= result.total <= 1.0

    def test_level_order_completeness(self) -> None:
        assert set(LEVEL_ORDER.keys()) == {
            "Junior", "Mid", "Senior", "Lead", "Manager", "Director",
        }

    def test_related_departments_symmetry_coverage(self) -> None:
        assert "Engineering" in RELATED_DEPARTMENTS
        assert "Data Science" in RELATED_DEPARTMENTS.get("Engineering", set())
