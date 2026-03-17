"""API route definitions for the Internal Mobility Matching service."""

from __future__ import annotations

import time

from fastapi import APIRouter, HTTPException, Request

from src.api.schemas import (
    CandidateOut,
    CourseOut,
    ExplanationOut,
    FeatureBreakdownOut,
    GapAnalysisResponse,
    GapRequest,
    HealthResponse,
    JobCandidatesRequest,
    JobCandidatesResponse,
    MatchOut,
    MatchRequest,
    RecommendationResponse,
    SkillGapOut,
)
from src.matching.engine import HybridMatchingEngine
from src.matching.gap_analysis import GapAnalyser

router = APIRouter(prefix="/api/v1", tags=["matching"])


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_engine(request: Request) -> HybridMatchingEngine:
    result: HybridMatchingEngine = request.app.state.engine
    return result


def _get_gap_analyser(request: Request) -> GapAnalyser:
    result: GapAnalyser = request.app.state.gap_analyser
    return result


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@router.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    """Service health check."""
    start_time: float = request.app.state.start_time
    engine = _get_engine(request)
    n_emp = len(engine._employees_df) if engine._employees_df is not None else 0
    n_job = len(engine._jobs_df) if engine._jobs_df is not None else 0
    return HealthResponse(
        status="ok",
        engine_loaded=engine._employee_embeddings is not None,
        num_employees=n_emp,
        num_jobs=n_job,
        uptime_seconds=round(time.time() - start_time, 1),
    )


@router.post("/recommend", response_model=RecommendationResponse)
async def recommend(
    body: MatchRequest,
    request: Request,
) -> RecommendationResponse:
    """Get job recommendations for an employee."""
    engine = _get_engine(request)
    recs = engine.recommend_for_employee(body.employee_id)

    if not recs.matches:
        raise HTTPException(
            status_code=404,
            detail=f"No matches found for {body.employee_id}",
        )

    matches_out: list[MatchOut] = []
    for m in recs.matches[: body.top_k]:
        features_out = None
        if m.feature_breakdown:
            fb = m.feature_breakdown
            features_out = FeatureBreakdownOut(
                skill_overlap=fb.skill_overlap,
                level_compatibility=fb.level_compatibility,
                department_affinity=fb.department_affinity,
                tenure_fitness=fb.tenure_fitness,
                performance_bonus=fb.performance_bonus,
            )
        explanation_out = None
        if m.explanation:
            explanation_out = ExplanationOut(
                strengths=m.explanation.strengths,
                gaps=m.explanation.gaps,
                summary=m.explanation.summary,
            )
        matches_out.append(MatchOut(
            job_id=m.job_id,
            job_title=m.job_title,
            text_score=m.text_score,
            structured_score=m.structured_score,
            final_score=m.final_score,
            rank=m.rank,
            features=features_out,
            explanation=explanation_out,
        ))

    return RecommendationResponse(
        employee_id=recs.employee_id,
        employee_name=recs.employee_name,
        current_department=recs.current_department,
        current_level=recs.current_level,
        matches=matches_out,
    )


@router.post("/candidates", response_model=JobCandidatesResponse)
async def candidates(
    body: JobCandidatesRequest,
    request: Request,
) -> JobCandidatesResponse:
    """Get top candidates for a job."""
    engine = _get_engine(request)
    results = engine.recommend_for_job(body.job_id, top_k=body.top_k)

    if not results:
        raise HTTPException(
            status_code=404,
            detail=f"No candidates found for {body.job_id}",
        )

    return JobCandidatesResponse(
        job_id=body.job_id,
        candidates=[
            CandidateOut(
                employee_id=m.employee_id,
                text_score=m.text_score,
                structured_score=m.structured_score,
                final_score=m.final_score,
                rank=m.rank,
            )
            for m in results
        ],
    )


@router.post("/gap-analysis", response_model=GapAnalysisResponse)
async def gap_analysis(
    body: GapRequest,
    request: Request,
) -> GapAnalysisResponse:
    """Analyse skill gaps for an employee-job pair."""
    engine = _get_engine(request)
    analyser = _get_gap_analyser(request)

    assert engine._employees_df is not None
    assert engine._jobs_df is not None

    emp_mask = engine._employees_df["employee_id"] == body.employee_id
    job_mask = engine._jobs_df["job_id"] == body.job_id

    if not emp_mask.any():
        raise HTTPException(404, f"Employee {body.employee_id} not found")
    if not job_mask.any():
        raise HTTPException(404, f"Job {body.job_id} not found")

    emp = engine._employees_df[emp_mask].iloc[0]
    job = engine._jobs_df[job_mask].iloc[0]

    emp_skills = set(str(emp["skills"]).split("|"))
    skill_levels = analyser._parse_skill_levels(
        str(emp.get("skill_levels", "")),
    )
    req = set(str(job["required_skills"]).split("|"))
    pref = set(str(job["preferred_skills"]).split("|"))

    result = analyser.analyse(
        employee_skills=emp_skills,
        employee_skill_levels=skill_levels,
        job_required_skills=req,
        job_preferred_skills=pref,
        employee_id=body.employee_id,
        job_id=body.job_id,
    )

    return GapAnalysisResponse(
        employee_id=result.employee_id,
        job_id=result.job_id,
        match_percentage=result.match_percentage,
        readiness_label=result.readiness_label,
        gaps=[
            SkillGapOut(
                skill=g.skill,
                is_required=g.is_required,
                current_level=g.current_level,
                target_level=g.target_level,
                priority=g.priority,
            )
            for g in result.gaps
        ],
        recommended_courses=[
            CourseOut(
                course_id=c.course_id,
                title=c.title,
                skills_covered=c.skills_covered,
                difficulty=c.difficulty,
                duration_hours=c.duration_hours,
                provider=c.provider,
                rating=c.rating,
                relevance_score=c.relevance_score,
            )
            for c in result.recommended_courses
        ],
        estimated_training_hours=result.estimated_training_hours,
    )
