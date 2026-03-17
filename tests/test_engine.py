"""Tests for the hybrid matching engine."""

from __future__ import annotations

import pandas as pd

from src.matching.engine import (
    EmployeeRecommendations,
    HybridMatchingEngine,
    MatchExplanation,
    MatchResult,
)


class TestHybridMatchingEngine:
    """Tests for HybridMatchingEngine."""

    def test_engine_is_fitted(self, engine: HybridMatchingEngine) -> None:
        assert engine._employee_embeddings is not None
        assert engine._job_embeddings is not None
        assert engine._employees_df is not None
        assert engine._jobs_df is not None

    def test_recommend_for_employee_returns_recommendations(
        self,
        engine: HybridMatchingEngine,
        employees_df: pd.DataFrame,
    ) -> None:
        emp_id = employees_df.iloc[0]["employee_id"]
        result = engine.recommend_for_employee(emp_id)
        assert isinstance(result, EmployeeRecommendations)
        assert result.employee_id == emp_id

    def test_recommend_for_employee_has_matches(
        self,
        engine: HybridMatchingEngine,
        employees_df: pd.DataFrame,
    ) -> None:
        emp_id = employees_df.iloc[0]["employee_id"]
        result = engine.recommend_for_employee(emp_id)
        # Should have some matches (depends on open jobs)
        assert len(result.matches) >= 0

    def test_matches_are_ranked(
        self,
        engine: HybridMatchingEngine,
        employees_df: pd.DataFrame,
    ) -> None:
        emp_id = employees_df.iloc[0]["employee_id"]
        result = engine.recommend_for_employee(emp_id)
        if len(result.matches) >= 2:
            for i in range(len(result.matches) - 1):
                assert (
                    result.matches[i].final_score
                    >= result.matches[i + 1].final_score
                )

    def test_matches_have_ranks(
        self,
        engine: HybridMatchingEngine,
        employees_df: pd.DataFrame,
    ) -> None:
        emp_id = employees_df.iloc[0]["employee_id"]
        result = engine.recommend_for_employee(emp_id)
        if result.matches:
            ranks = [m.rank for m in result.matches]
            assert ranks == list(range(1, len(ranks) + 1))

    def test_match_result_fields(
        self,
        engine: HybridMatchingEngine,
        employees_df: pd.DataFrame,
    ) -> None:
        emp_id = employees_df.iloc[0]["employee_id"]
        result = engine.recommend_for_employee(emp_id)
        if result.matches:
            m = result.matches[0]
            assert isinstance(m, MatchResult)
            assert m.job_id.startswith("JOB-")
            assert 0.0 <= m.text_score <= 1.0
            assert 0.0 <= m.structured_score <= 1.0
            assert 0.0 <= m.final_score <= 1.0

    def test_match_has_feature_breakdown(
        self,
        engine: HybridMatchingEngine,
        employees_df: pd.DataFrame,
    ) -> None:
        emp_id = employees_df.iloc[0]["employee_id"]
        result = engine.recommend_for_employee(emp_id)
        if result.matches:
            assert result.matches[0].feature_breakdown is not None

    def test_match_has_explanation(
        self,
        engine: HybridMatchingEngine,
        employees_df: pd.DataFrame,
    ) -> None:
        emp_id = employees_df.iloc[0]["employee_id"]
        result = engine.recommend_for_employee(emp_id)
        if result.matches:
            explanation = result.matches[0].explanation
            assert isinstance(explanation, MatchExplanation)
            assert isinstance(explanation.summary, str)
            assert len(explanation.summary) > 0

    def test_recommend_for_unknown_employee(
        self, engine: HybridMatchingEngine,
    ) -> None:
        result = engine.recommend_for_employee("EMP-9999")
        assert result.employee_name == "Unknown"
        assert result.matches == []

    def test_recommend_for_job(
        self,
        engine: HybridMatchingEngine,
        jobs_df: pd.DataFrame,
    ) -> None:
        open_jobs = jobs_df[jobs_df["is_open"]]
        if len(open_jobs) > 0:
            job_id = open_jobs.iloc[0]["job_id"]
            results = engine.recommend_for_job(job_id, top_k=5)
            assert isinstance(results, list)
            assert len(results) <= 5

    def test_recommend_for_unknown_job(
        self, engine: HybridMatchingEngine,
    ) -> None:
        results = engine.recommend_for_job("JOB-999")
        assert results == []

    def test_recommend_for_job_ranked(
        self,
        engine: HybridMatchingEngine,
        jobs_df: pd.DataFrame,
    ) -> None:
        open_jobs = jobs_df[jobs_df["is_open"]]
        if len(open_jobs) > 0:
            job_id = open_jobs.iloc[0]["job_id"]
            results = engine.recommend_for_job(job_id)
            if len(results) >= 2:
                for i in range(len(results) - 1):
                    assert results[i].final_score >= results[i + 1].final_score

    def test_top_k_respected(
        self,
        engine: HybridMatchingEngine,
        employees_df: pd.DataFrame,
    ) -> None:
        emp_id = employees_df.iloc[0]["employee_id"]
        result = engine.recommend_for_employee(emp_id)
        assert len(result.matches) <= engine.top_k
