"""Pydantic v2 request/response models for the Mobility Matching API."""

from __future__ import annotations

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


class HealthResponse(BaseModel):
    """Health-check response."""

    status: str = "ok"
    engine_loaded: bool = False
    num_employees: int = 0
    num_jobs: int = 0
    uptime_seconds: float = 0.0


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------


class MatchRequest(BaseModel):
    """Request recommendations for an employee."""

    employee_id: str = Field(..., pattern=r"^EMP-\d{4}$")
    top_k: int = Field(default=10, ge=1, le=50)


class FeatureBreakdownOut(BaseModel):
    """Structured feature score breakdown."""

    skill_overlap: float
    level_compatibility: float
    department_affinity: float
    tenure_fitness: float
    performance_bonus: float


class ExplanationOut(BaseModel):
    """Human-readable match explanation."""

    strengths: list[str] = []
    gaps: list[str] = []
    summary: str = ""


class MatchOut(BaseModel):
    """A single match result."""

    job_id: str
    job_title: str
    text_score: float
    structured_score: float
    final_score: float
    rank: int
    features: FeatureBreakdownOut | None = None
    explanation: ExplanationOut | None = None


class RecommendationResponse(BaseModel):
    """Full recommendation response."""

    employee_id: str
    employee_name: str
    current_department: str
    current_level: str
    matches: list[MatchOut] = []


# ---------------------------------------------------------------------------
# Job candidates
# ---------------------------------------------------------------------------


class JobCandidatesRequest(BaseModel):
    """Request candidates for a job."""

    job_id: str = Field(..., pattern=r"^JOB-\d{3}$")
    top_k: int = Field(default=10, ge=1, le=50)


class CandidateOut(BaseModel):
    """A single candidate result."""

    employee_id: str
    text_score: float
    structured_score: float
    final_score: float
    rank: int


class JobCandidatesResponse(BaseModel):
    """Candidates response for a job."""

    job_id: str
    candidates: list[CandidateOut] = []


# ---------------------------------------------------------------------------
# Gap Analysis
# ---------------------------------------------------------------------------


class GapRequest(BaseModel):
    """Request gap analysis for an employee-job pair."""

    employee_id: str = Field(..., pattern=r"^EMP-\d{4}$")
    job_id: str = Field(..., pattern=r"^JOB-\d{3}$")


class SkillGapOut(BaseModel):
    """A single skill gap."""

    skill: str
    is_required: bool
    current_level: str
    target_level: str
    priority: str


class CourseOut(BaseModel):
    """A recommended course."""

    course_id: str
    title: str
    skills_covered: list[str]
    difficulty: str
    duration_hours: int
    provider: str
    rating: float
    relevance_score: float


class GapAnalysisResponse(BaseModel):
    """Full gap analysis response."""

    employee_id: str
    job_id: str
    match_percentage: float
    readiness_label: str
    gaps: list[SkillGapOut] = []
    recommended_courses: list[CourseOut] = []
    estimated_training_hours: int = 0
