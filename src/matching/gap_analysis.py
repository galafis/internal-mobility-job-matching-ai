"""Skill gap analysis and course recommendation module.

Identifies missing skills for an employee relative to a target job,
assesses gap severity, and suggests relevant training courses.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd
from loguru import logger


@dataclass
class SkillGap:
    """A single skill gap identified for an employee."""

    skill: str
    is_required: bool
    current_level: str  # "none", "beginner", "intermediate", etc.
    target_level: str  # what the job needs
    priority: str  # "critical", "important", "nice_to_have"


@dataclass
class CourseRecommendation:
    """A training course recommended to close a skill gap."""

    course_id: str
    title: str
    skills_covered: list[str]
    difficulty: str
    duration_hours: int
    provider: str
    rating: float
    relevance_score: float  # how many gap skills it covers


@dataclass
class GapAnalysisResult:
    """Complete gap analysis for an employee-job pair."""

    employee_id: str
    job_id: str
    total_required: int
    matched_required: int
    match_percentage: float
    gaps: list[SkillGap] = field(default_factory=list)
    recommended_courses: list[CourseRecommendation] = field(
        default_factory=list,
    )
    estimated_training_hours: int = 0
    readiness_label: str = ""  # "ready", "near_ready", "needs_development"


class GapAnalyser:
    """Analyse skill gaps and recommend training paths."""

    def __init__(self, courses_df: pd.DataFrame) -> None:
        self._courses = courses_df[courses_df["is_active"]].copy()

    def analyse(
        self,
        employee_skills: set[str],
        employee_skill_levels: dict[str, str],
        job_required_skills: set[str],
        job_preferred_skills: set[str],
        employee_id: str = "",
        job_id: str = "",
    ) -> GapAnalysisResult:
        """Perform gap analysis for a single employee-job pair."""
        gaps: list[SkillGap] = []

        # Required skill gaps
        for skill in job_required_skills:
            current = employee_skill_levels.get(skill, "none")
            if skill not in employee_skills:
                gaps.append(SkillGap(
                    skill=skill,
                    is_required=True,
                    current_level="none",
                    target_level="intermediate",
                    priority="critical",
                ))
            elif current in ("beginner",):
                gaps.append(SkillGap(
                    skill=skill,
                    is_required=True,
                    current_level=current,
                    target_level="intermediate",
                    priority="important",
                ))

        # Preferred skill gaps
        for skill in job_preferred_skills:
            if skill not in employee_skills:
                gaps.append(SkillGap(
                    skill=skill,
                    is_required=False,
                    current_level="none",
                    target_level="beginner",
                    priority="nice_to_have",
                ))

        matched_req = len(job_required_skills & employee_skills)
        total_req = len(job_required_skills)
        match_pct = (
            round(matched_req / total_req * 100, 1)
            if total_req > 0
            else 100.0
        )

        # Readiness assessment
        critical_gaps = sum(1 for g in gaps if g.priority == "critical")
        if critical_gaps == 0 and match_pct >= 80:
            readiness = "ready"
        elif critical_gaps <= 2 and match_pct >= 50:
            readiness = "near_ready"
        else:
            readiness = "needs_development"

        # Find courses for gaps
        gap_skills = {g.skill for g in gaps}
        courses = self._recommend_courses(gap_skills, gaps)
        total_hours = sum(c.duration_hours for c in courses[:5])

        return GapAnalysisResult(
            employee_id=employee_id,
            job_id=job_id,
            total_required=total_req,
            matched_required=matched_req,
            match_percentage=match_pct,
            gaps=gaps,
            recommended_courses=courses[:5],
            estimated_training_hours=total_hours,
            readiness_label=readiness,
        )

    def _recommend_courses(
        self,
        gap_skills: set[str],
        gaps: list[SkillGap],
    ) -> list[CourseRecommendation]:
        """Find the best courses to close identified gaps."""
        if not gap_skills:
            return []

        priority_map = {g.skill: g.priority for g in gaps}
        recommendations: list[CourseRecommendation] = []

        for _, course in self._courses.iterrows():
            course_skills = set(str(course["skills_taught"]).split("|"))
            overlap = gap_skills & course_skills

            if not overlap:
                continue

            # Score: critical skills count 3x, important 2x, nice 1x
            relevance = sum(
                3.0 if priority_map.get(s) == "critical"
                else 2.0 if priority_map.get(s) == "important"
                else 1.0
                for s in overlap
            )
            relevance = round(relevance / max(len(gap_skills), 1), 3)

            recommendations.append(CourseRecommendation(
                course_id=course["course_id"],
                title=course["title"],
                skills_covered=sorted(overlap),
                difficulty=course["difficulty"],
                duration_hours=int(course["duration_hours"]),
                provider=course["provider"],
                rating=float(course["rating"]),
                relevance_score=relevance,
            ))

        # Sort by relevance * rating
        recommendations.sort(
            key=lambda c: c.relevance_score * c.rating,
            reverse=True,
        )

        return recommendations

    def batch_analyse(
        self,
        employees_df: pd.DataFrame,
        jobs_df: pd.DataFrame,
        pairs: list[tuple[str, str]],
    ) -> list[GapAnalysisResult]:
        """Analyse gaps for multiple employee-job pairs."""
        results: list[GapAnalysisResult] = []

        emp_map = {
            row["employee_id"]: row
            for _, row in employees_df.iterrows()
        }
        job_map = {
            row["job_id"]: row
            for _, row in jobs_df.iterrows()
        }

        for emp_id, job_id in pairs:
            emp = emp_map.get(emp_id)
            job = job_map.get(job_id)
            if emp is None or job is None:
                continue

            emp_skills = set(str(emp["skills"]).split("|"))
            skill_levels = self._parse_skill_levels(
                str(emp.get("skill_levels", "")),
            )
            req = set(str(job["required_skills"]).split("|"))
            pref = set(str(job["preferred_skills"]).split("|"))

            result = self.analyse(
                employee_skills=emp_skills,
                employee_skill_levels=skill_levels,
                job_required_skills=req,
                job_preferred_skills=pref,
                employee_id=emp_id,
                job_id=job_id,
            )
            results.append(result)

        logger.info("Gap analysis complete: {} pairs", len(results))
        return results

    @staticmethod
    def _parse_skill_levels(raw: str) -> dict[str, str]:
        """Parse 'Python:advanced|SQL:intermediate' format."""
        if not raw:
            return {}
        result: dict[str, str] = {}
        for pair in raw.split("|"):
            if ":" in pair:
                skill, level = pair.rsplit(":", 1)
                result[skill] = level
        return result
