"""Hybrid matching engine combining text similarity and structured features.

Produces ranked lists of job recommendations for each employee,
with explainable score breakdowns.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from loguru import logger

from src.matching.embeddings import EmbeddingEngine
from src.matching.features import FeatureScores, StructuredScorer

# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class MatchExplanation:
    """Human-readable explanation of why a match was recommended."""

    strengths: list[str] = field(default_factory=list)
    gaps: list[str] = field(default_factory=list)
    summary: str = ""


@dataclass
class MatchResult:
    """A single employee-job match with scores and explanation."""

    employee_id: str
    job_id: str
    job_title: str
    text_score: float
    structured_score: float
    final_score: float
    rank: int
    feature_breakdown: FeatureScores | None = None
    explanation: MatchExplanation | None = None


@dataclass
class EmployeeRecommendations:
    """All job recommendations for a single employee."""

    employee_id: str
    employee_name: str
    current_department: str
    current_level: str
    matches: list[MatchResult] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Matching Engine
# ---------------------------------------------------------------------------


class HybridMatchingEngine:
    """Combine text embeddings and structured features for job matching."""

    def __init__(
        self,
        text_weight: float = 0.55,
        structured_weight: float = 0.45,
        embedding_model: str = "all-MiniLM-L6-v2",
        use_transformer: bool = True,
        top_k: int = 10,
    ) -> None:
        self.text_weight = text_weight
        self.structured_weight = structured_weight
        self.top_k = top_k

        self._embedder = EmbeddingEngine(
            model_name=embedding_model,
            use_transformer=use_transformer,
        )
        self._scorer = StructuredScorer()

        self._employee_embeddings: np.ndarray | None = None
        self._job_embeddings: np.ndarray | None = None
        self._employees_df: pd.DataFrame | None = None
        self._jobs_df: pd.DataFrame | None = None

    def fit(
        self,
        employees_df: pd.DataFrame,
        jobs_df: pd.DataFrame,
    ) -> None:
        """Pre-compute embeddings for all employees and jobs."""
        self._employees_df = employees_df
        self._jobs_df = jobs_df

        # Build corpus for TF-IDF fitting
        all_texts = (
            employees_df["profile_text"].tolist()
            + jobs_df["description"].tolist()
        )
        if not self._embedder.use_transformer:
            self._embedder.fit_tfidf(all_texts)

        self._employee_embeddings = self._embedder.encode(
            employees_df["profile_text"].tolist(),
        )
        self._job_embeddings = self._embedder.encode(
            jobs_df["description"].tolist(),
        )

        logger.info(
            "Engine fitted: {} employees, {} jobs (method={})",
            len(employees_df),
            len(jobs_df),
            "transformer" if self._embedder.use_transformer else "tfidf",
        )

    def recommend_for_employee(
        self,
        employee_id: str,
    ) -> EmployeeRecommendations:
        """Get top-K job recommendations for an employee."""
        assert self._employees_df is not None
        assert self._jobs_df is not None
        assert self._employee_embeddings is not None
        assert self._job_embeddings is not None

        emp_mask = self._employees_df["employee_id"] == employee_id
        if not emp_mask.any():
            return EmployeeRecommendations(
                employee_id=employee_id,
                employee_name="Unknown",
                current_department="Unknown",
                current_level="Unknown",
            )

        emp_idx = int(emp_mask.values.argmax())
        emp = self._employees_df.iloc[emp_idx]

        # Text similarity
        emp_emb = self._employee_embeddings[emp_idx].reshape(1, -1)
        text_scores = EmbeddingEngine.compute_similarity(
            emp_emb, self._job_embeddings,
        )[0]

        # Structured scores for each job
        emp_skills = set(str(emp["skills"]).split("|"))
        matches: list[MatchResult] = []

        open_jobs = self._jobs_df[self._jobs_df["is_open"]]

        for _j_idx, (_, job) in enumerate(open_jobs.iterrows()):
            original_idx = self._jobs_df.index.get_loc(job.name)

            req_skills = set(str(job["required_skills"]).split("|"))
            pref_skills = set(str(job["preferred_skills"]).split("|"))

            feature_scores = self._scorer.score(
                employee_skills=emp_skills,
                job_required_skills=req_skills,
                job_preferred_skills=pref_skills,
                employee_level=emp["level"],
                job_level=job["level"],
                employee_dept=emp["department"],
                job_dept=job["department"],
                employee_tenure=float(emp["tenure_years"]),
                job_min_tenure=float(job["min_tenure_years"]),
                performance_rating=float(emp["performance_rating"]),
            )

            text_sim = float(text_scores[original_idx])
            final = (
                self.text_weight * text_sim
                + self.structured_weight * feature_scores.total
            )

            explanation = self._explain_match(
                emp_skills, req_skills, pref_skills,
                emp["level"], job["level"],
                emp["department"], job["department"],
                feature_scores,
            )

            matches.append(MatchResult(
                employee_id=employee_id,
                job_id=job["job_id"],
                job_title=job["title"],
                text_score=round(text_sim, 4),
                structured_score=feature_scores.total,
                final_score=round(final, 4),
                rank=0,
                feature_breakdown=feature_scores,
                explanation=explanation,
            ))

        # Sort by final score and assign ranks
        matches.sort(key=lambda m: m.final_score, reverse=True)
        for rank, match in enumerate(matches[: self.top_k], 1):
            match.rank = rank

        return EmployeeRecommendations(
            employee_id=employee_id,
            employee_name=emp["name"],
            current_department=emp["department"],
            current_level=emp["level"],
            matches=matches[: self.top_k],
        )

    def recommend_for_job(
        self,
        job_id: str,
        top_k: int | None = None,
    ) -> list[MatchResult]:
        """Get top candidates for a specific job."""
        assert self._employees_df is not None
        assert self._jobs_df is not None
        assert self._employee_embeddings is not None
        assert self._job_embeddings is not None

        k = top_k or self.top_k
        job_mask = self._jobs_df["job_id"] == job_id
        if not job_mask.any():
            return []

        job_idx = int(job_mask.values.argmax())
        job = self._jobs_df.iloc[job_idx]

        job_emb = self._job_embeddings[job_idx].reshape(1, -1)
        text_scores = EmbeddingEngine.compute_similarity(
            job_emb, self._employee_embeddings,
        )[0]

        req_skills = set(str(job["required_skills"]).split("|"))
        pref_skills = set(str(job["preferred_skills"]).split("|"))

        matches: list[MatchResult] = []
        active = self._employees_df[self._employees_df["is_active"]]

        for _e_idx, (_, emp) in enumerate(active.iterrows()):
            original_idx = self._employees_df.index.get_loc(emp.name)
            emp_skills = set(str(emp["skills"]).split("|"))

            feature_scores = self._scorer.score(
                employee_skills=emp_skills,
                job_required_skills=req_skills,
                job_preferred_skills=pref_skills,
                employee_level=emp["level"],
                job_level=job["level"],
                employee_dept=emp["department"],
                job_dept=job["department"],
                employee_tenure=float(emp["tenure_years"]),
                job_min_tenure=float(job["min_tenure_years"]),
                performance_rating=float(emp["performance_rating"]),
            )

            text_sim = float(text_scores[original_idx])
            final = (
                self.text_weight * text_sim
                + self.structured_weight * feature_scores.total
            )

            matches.append(MatchResult(
                employee_id=emp["employee_id"],
                job_id=job_id,
                job_title=job["title"],
                text_score=round(text_sim, 4),
                structured_score=feature_scores.total,
                final_score=round(final, 4),
                rank=0,
                feature_breakdown=feature_scores,
            ))

        matches.sort(key=lambda m: m.final_score, reverse=True)
        for rank, match in enumerate(matches[:k], 1):
            match.rank = rank
        return matches[:k]

    @staticmethod
    def _explain_match(
        emp_skills: set[str],
        req_skills: set[str],
        pref_skills: set[str],
        emp_level: str,
        job_level: str,
        emp_dept: str,
        job_dept: str,
        features: FeatureScores,
    ) -> MatchExplanation:
        """Generate human-readable match explanation."""
        strengths: list[str] = []
        gaps: list[str] = []

        matched_req = emp_skills & req_skills
        missing_req = req_skills - emp_skills
        matched_pref = emp_skills & pref_skills

        if matched_req:
            strengths.append(
                f"Matches {len(matched_req)}/{len(req_skills)} "
                f"required skills: {', '.join(sorted(matched_req))}",
            )
        if matched_pref:
            strengths.append(
                f"Has {len(matched_pref)} preferred skills: "
                f"{', '.join(sorted(matched_pref))}",
            )
        if features.level_compatibility >= 0.85:
            strengths.append("Level is well-aligned with the position")
        if emp_dept == job_dept:
            strengths.append("Same department — smooth transition")
        if features.performance_bonus >= 0.75:
            strengths.append("Strong performance track record")

        if missing_req:
            gaps.append(
                f"Missing {len(missing_req)} required skills: "
                f"{', '.join(sorted(missing_req))}",
            )
        if features.level_compatibility < 0.5:
            gaps.append(
                f"Level gap: {emp_level} → {job_level}",
            )
        if features.tenure_fitness < 0.8:
            gaps.append("Below minimum tenure requirement")

        if features.total >= 0.7:
            summary = "Strong match with high alignment"
        elif features.total >= 0.5:
            summary = "Moderate match with development potential"
        else:
            summary = "Stretch opportunity requiring skill development"

        return MatchExplanation(
            strengths=strengths,
            gaps=gaps,
            summary=summary,
        )
