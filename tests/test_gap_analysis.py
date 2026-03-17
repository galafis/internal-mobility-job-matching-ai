"""Tests for the gap analysis module."""

from __future__ import annotations

import pandas as pd

from src.matching.gap_analysis import (
    CourseRecommendation,
    GapAnalyser,
    GapAnalysisResult,
)


class TestGapAnalyser:
    """Tests for GapAnalyser."""

    def test_analyse_returns_result(
        self, gap_analyser: GapAnalyser,
    ) -> None:
        result = gap_analyser.analyse(
            employee_skills={"Python", "SQL"},
            employee_skill_levels={"Python": "advanced", "SQL": "intermediate"},
            job_required_skills={"Python", "SQL", "Docker"},
            job_preferred_skills={"AWS"},
            employee_id="EMP-0001",
            job_id="JOB-001",
        )
        assert isinstance(result, GapAnalysisResult)
        assert result.employee_id == "EMP-0001"
        assert result.job_id == "JOB-001"

    def test_identifies_missing_required_skills(
        self, gap_analyser: GapAnalyser,
    ) -> None:
        result = gap_analyser.analyse(
            employee_skills={"Python"},
            employee_skill_levels={"Python": "advanced"},
            job_required_skills={"Python", "SQL", "Docker"},
            job_preferred_skills=set(),
        )
        gap_skills = {g.skill for g in result.gaps if g.is_required}
        assert "SQL" in gap_skills
        assert "Docker" in gap_skills

    def test_identifies_beginner_level_gaps(
        self, gap_analyser: GapAnalyser,
    ) -> None:
        result = gap_analyser.analyse(
            employee_skills={"Python", "Docker"},
            employee_skill_levels={
                "Python": "advanced",
                "Docker": "beginner",
            },
            job_required_skills={"Python", "Docker"},
            job_preferred_skills=set(),
        )
        docker_gaps = [g for g in result.gaps if g.skill == "Docker"]
        assert len(docker_gaps) == 1
        assert docker_gaps[0].priority == "important"

    def test_identifies_preferred_skill_gaps(
        self, gap_analyser: GapAnalyser,
    ) -> None:
        result = gap_analyser.analyse(
            employee_skills={"Python"},
            employee_skill_levels={"Python": "advanced"},
            job_required_skills={"Python"},
            job_preferred_skills={"AWS", "Docker"},
        )
        pref_gaps = [g for g in result.gaps if not g.is_required]
        assert len(pref_gaps) == 2

    def test_match_percentage(
        self, gap_analyser: GapAnalyser,
    ) -> None:
        result = gap_analyser.analyse(
            employee_skills={"Python", "SQL"},
            employee_skill_levels={
                "Python": "advanced",
                "SQL": "intermediate",
            },
            job_required_skills={"Python", "SQL", "Docker", "AWS"},
            job_preferred_skills=set(),
        )
        assert result.match_percentage == 50.0

    def test_full_match_percentage(
        self, gap_analyser: GapAnalyser,
    ) -> None:
        result = gap_analyser.analyse(
            employee_skills={"Python", "SQL"},
            employee_skill_levels={
                "Python": "advanced",
                "SQL": "advanced",
            },
            job_required_skills={"Python", "SQL"},
            job_preferred_skills=set(),
        )
        assert result.match_percentage == 100.0

    def test_readiness_ready(
        self, gap_analyser: GapAnalyser,
    ) -> None:
        result = gap_analyser.analyse(
            employee_skills={"Python", "SQL", "Docker", "AWS"},
            employee_skill_levels={
                "Python": "advanced",
                "SQL": "advanced",
                "Docker": "intermediate",
                "AWS": "intermediate",
            },
            job_required_skills={"Python", "SQL", "Docker", "AWS"},
            job_preferred_skills=set(),
        )
        assert result.readiness_label == "ready"

    def test_readiness_needs_development(
        self, gap_analyser: GapAnalyser,
    ) -> None:
        result = gap_analyser.analyse(
            employee_skills=set(),
            employee_skill_levels={},
            job_required_skills={"Python", "SQL", "Docker", "AWS", "K8s"},
            job_preferred_skills=set(),
        )
        assert result.readiness_label == "needs_development"

    def test_recommended_courses(
        self, gap_analyser: GapAnalyser,
    ) -> None:
        result = gap_analyser.analyse(
            employee_skills=set(),
            employee_skill_levels={},
            job_required_skills={"Python", "SQL"},
            job_preferred_skills=set(),
        )
        # May or may not find courses depending on generated data
        for course in result.recommended_courses:
            assert isinstance(course, CourseRecommendation)
            assert course.relevance_score > 0

    def test_estimated_training_hours(
        self, gap_analyser: GapAnalyser,
    ) -> None:
        result = gap_analyser.analyse(
            employee_skills=set(),
            employee_skill_levels={},
            job_required_skills={"Python", "SQL", "Docker"},
            job_preferred_skills=set(),
        )
        assert result.estimated_training_hours >= 0

    def test_no_gaps_when_fully_qualified(
        self, gap_analyser: GapAnalyser,
    ) -> None:
        result = gap_analyser.analyse(
            employee_skills={"Python", "SQL"},
            employee_skill_levels={
                "Python": "expert",
                "SQL": "expert",
            },
            job_required_skills={"Python", "SQL"},
            job_preferred_skills=set(),
        )
        assert len(result.gaps) == 0

    def test_parse_skill_levels(self) -> None:
        result = GapAnalyser._parse_skill_levels(
            "Python:advanced|SQL:intermediate|Docker:beginner",
        )
        assert result == {
            "Python": "advanced",
            "SQL": "intermediate",
            "Docker": "beginner",
        }

    def test_parse_skill_levels_empty(self) -> None:
        assert GapAnalyser._parse_skill_levels("") == {}

    def test_batch_analyse(
        self,
        gap_analyser: GapAnalyser,
        employees_df: pd.DataFrame,
        jobs_df: pd.DataFrame,
    ) -> None:
        pairs = [
            (employees_df.iloc[0]["employee_id"], jobs_df.iloc[0]["job_id"]),
            (employees_df.iloc[1]["employee_id"], jobs_df.iloc[1]["job_id"]),
        ]
        results = gap_analyser.batch_analyse(employees_df, jobs_df, pairs)
        assert len(results) == 2
        for r in results:
            assert isinstance(r, GapAnalysisResult)
