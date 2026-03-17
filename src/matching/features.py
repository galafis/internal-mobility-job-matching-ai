"""Structured feature scoring for employee-job matching.

Computes similarity based on non-text features: skill overlap,
level compatibility, department affinity, tenure fitness, and
performance rating.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class FeatureScores:
    """Breakdown of structured feature scores for a match."""

    skill_overlap: float  # Jaccard-like skill match ratio
    level_compatibility: float  # How close the levels are
    department_affinity: float  # Same/related department bonus
    tenure_fitness: float  # Meets minimum tenure?
    performance_bonus: float  # High performers get a boost
    total: float  # Weighted combination


# Level hierarchy for computing distance
LEVEL_ORDER: dict[str, int] = {
    "Junior": 0,
    "Mid": 1,
    "Senior": 2,
    "Lead": 3,
    "Manager": 4,
    "Director": 5,
}

# Departments that are commonly related for internal transfers
RELATED_DEPARTMENTS: dict[str, set[str]] = {
    "Engineering": {"Data Science", "Product", "Operations"},
    "Data Science": {"Engineering", "Product", "Marketing"},
    "Product": {"Engineering", "Design", "Data Science"},
    "Design": {"Product", "Marketing"},
    "Finance": {"Operations", "Legal"},
    "Human Resources": {"Legal", "Operations"},
    "Marketing": {"Sales", "Product", "Data Science"},
    "Sales": {"Marketing", "Operations"},
    "Operations": {"Engineering", "Finance", "Sales"},
    "Legal": {"Finance", "Human Resources"},
}


class StructuredScorer:
    """Compute structured (non-text) feature scores."""

    def __init__(
        self,
        skill_weight: float = 0.40,
        level_weight: float = 0.20,
        dept_weight: float = 0.15,
        tenure_weight: float = 0.10,
        performance_weight: float = 0.15,
    ) -> None:
        self.skill_weight = skill_weight
        self.level_weight = level_weight
        self.dept_weight = dept_weight
        self.tenure_weight = tenure_weight
        self.performance_weight = performance_weight

    def score(
        self,
        employee_skills: set[str],
        job_required_skills: set[str],
        job_preferred_skills: set[str],
        employee_level: str,
        job_level: str,
        employee_dept: str,
        job_dept: str,
        employee_tenure: float,
        job_min_tenure: float,
        performance_rating: float,
    ) -> FeatureScores:
        """Compute all structured feature scores for a match."""
        skill_score = self._skill_overlap(
            employee_skills, job_required_skills, job_preferred_skills,
        )
        level_score = self._level_compatibility(employee_level, job_level)
        dept_score = self._department_affinity(employee_dept, job_dept)
        tenure_score = self._tenure_fitness(employee_tenure, job_min_tenure)
        perf_score = self._performance_bonus(performance_rating)

        total = (
            self.skill_weight * skill_score
            + self.level_weight * level_score
            + self.dept_weight * dept_score
            + self.tenure_weight * tenure_score
            + self.performance_weight * perf_score
        )

        return FeatureScores(
            skill_overlap=round(skill_score, 4),
            level_compatibility=round(level_score, 4),
            department_affinity=round(dept_score, 4),
            tenure_fitness=round(tenure_score, 4),
            performance_bonus=round(perf_score, 4),
            total=round(total, 4),
        )

    @staticmethod
    def _skill_overlap(
        employee_skills: set[str],
        required: set[str],
        preferred: set[str],
    ) -> float:
        """Compute skill match ratio.

        Required skills get full weight; preferred get 50%.
        """
        if not required:
            return 0.5

        req_match = len(employee_skills & required) / len(required)
        pref_match = (
            len(employee_skills & preferred) / len(preferred)
            if preferred
            else 0.0
        )
        return req_match * 0.7 + pref_match * 0.3

    @staticmethod
    def _level_compatibility(
        emp_level: str,
        job_level: str,
    ) -> float:
        """Score level compatibility (0 to 1).

        Same level or one step up/down = best. Larger gaps penalised.
        """
        emp_idx = LEVEL_ORDER.get(emp_level, 1)
        job_idx = LEVEL_ORDER.get(job_level, 1)
        diff = job_idx - emp_idx

        if diff == 0:
            return 1.0
        if diff == 1:
            return 0.85  # promotion — slightly positive
        if diff == -1:
            return 0.60  # lateral/slight step down
        if diff == 2:
            return 0.40  # stretch role
        return max(0.0, 1.0 - abs(diff) * 0.3)

    @staticmethod
    def _department_affinity(
        emp_dept: str,
        job_dept: str,
    ) -> float:
        """Score department fit."""
        if emp_dept == job_dept:
            return 1.0
        related = RELATED_DEPARTMENTS.get(emp_dept, set())
        if job_dept in related:
            return 0.6
        return 0.2

    @staticmethod
    def _tenure_fitness(
        emp_tenure: float,
        min_tenure: float,
    ) -> float:
        """Score tenure fitness."""
        if emp_tenure >= min_tenure:
            return 1.0
        ratio = emp_tenure / max(min_tenure, 0.1)
        return max(0.0, ratio)

    @staticmethod
    def _performance_bonus(rating: float) -> float:
        """Convert 1-5 performance rating to 0-1 bonus."""
        return max(0.0, min(1.0, (rating - 1.0) / 4.0))
