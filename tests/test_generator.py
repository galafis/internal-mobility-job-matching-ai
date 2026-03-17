"""Tests for the synthetic data generator."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd

from src.data.generator import (
    ALL_SKILLS,
    DEPARTMENTS,
    LEVELS,
    SKILL_DOMAINS,
    MobilityDataGenerator,
)


class TestMobilityDataGenerator:
    """Tests for MobilityDataGenerator."""

    def test_generate_all_keys(
        self, generated_data: dict[str, pd.DataFrame],
    ) -> None:
        assert set(generated_data.keys()) == {
            "employees", "jobs", "courses", "career_history",
        }

    def test_employee_count(self, employees_df: pd.DataFrame) -> None:
        assert len(employees_df) == 30

    def test_job_count(self, jobs_df: pd.DataFrame) -> None:
        assert len(jobs_df) == 15

    def test_course_count(self, courses_df: pd.DataFrame) -> None:
        assert len(courses_df) == 20

    def test_employee_columns(self, employees_df: pd.DataFrame) -> None:
        expected = {
            "employee_id", "name", "department", "level",
            "tenure_years", "location", "skills", "skill_levels",
            "num_skills", "profile_text", "is_active",
            "open_to_move", "performance_rating",
        }
        assert expected.issubset(set(employees_df.columns))

    def test_job_columns(self, jobs_df: pd.DataFrame) -> None:
        expected = {
            "job_id", "title", "department", "level",
            "required_skills", "preferred_skills", "description",
            "min_tenure_years", "is_open",
        }
        assert expected.issubset(set(jobs_df.columns))

    def test_course_columns(self, courses_df: pd.DataFrame) -> None:
        expected = {
            "course_id", "title", "skills_taught", "difficulty",
            "duration_hours", "provider", "rating", "is_active",
        }
        assert expected.issubset(set(courses_df.columns))

    def test_employee_ids_format(self, employees_df: pd.DataFrame) -> None:
        for eid in employees_df["employee_id"]:
            assert eid.startswith("EMP-")
            assert len(eid) == 8

    def test_job_ids_format(self, jobs_df: pd.DataFrame) -> None:
        for jid in jobs_df["job_id"]:
            assert jid.startswith("JOB-")
            assert len(jid) == 7

    def test_employee_departments_valid(
        self, employees_df: pd.DataFrame,
    ) -> None:
        for dept in employees_df["department"]:
            assert dept in DEPARTMENTS

    def test_employee_levels_valid(
        self, employees_df: pd.DataFrame,
    ) -> None:
        for level in employees_df["level"]:
            assert level in LEVELS

    def test_skills_from_taxonomy(
        self, employees_df: pd.DataFrame,
    ) -> None:
        for skills_str in employees_df["skills"]:
            for skill in str(skills_str).split("|"):
                assert skill in ALL_SKILLS, f"Unknown skill: {skill}"

    def test_performance_rating_range(
        self, employees_df: pd.DataFrame,
    ) -> None:
        assert employees_df["performance_rating"].min() >= 1.0
        assert employees_df["performance_rating"].max() <= 5.0

    def test_tenure_non_negative(
        self, employees_df: pd.DataFrame,
    ) -> None:
        assert (employees_df["tenure_years"] >= 0).all()

    def test_career_history_references_employees(
        self,
        employees_df: pd.DataFrame,
        career_history_df: pd.DataFrame,
    ) -> None:
        emp_ids = set(employees_df["employee_id"])
        hist_emp_ids = set(career_history_df["employee_id"])
        assert hist_emp_ids.issubset(emp_ids)

    def test_save_to_csv(
        self,
        generator: MobilityDataGenerator,
        generated_data: dict[str, pd.DataFrame],
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = generator.save_to_csv(generated_data, tmp)
            assert len(paths) == 4
            for p in paths.values():
                assert Path(p).exists()
                df = pd.read_csv(p)
                assert len(df) > 0

    def test_reproducibility(self) -> None:
        gen1 = MobilityDataGenerator(n_employees=10, n_jobs=5, seed=123)
        gen2 = MobilityDataGenerator(n_employees=10, n_jobs=5, seed=123)
        d1 = gen1.generate_all()
        d2 = gen2.generate_all()
        pd.testing.assert_frame_equal(d1["employees"], d2["employees"])
        pd.testing.assert_frame_equal(d1["jobs"], d2["jobs"])

    def test_skill_domains_coverage(self) -> None:
        assert len(SKILL_DOMAINS) == 6
        assert len(ALL_SKILLS) == 60
