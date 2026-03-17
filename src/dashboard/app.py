"""Streamlit dashboard for Internal Mobility Job Matching.

Provides interactive exploration of employee-job matches, gap analysis,
and course recommendations.

Run: streamlit run src/dashboard/app.py --server.port 8501
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config.settings import get_settings
from src.data.generator import MobilityDataGenerator
from src.matching.engine import HybridMatchingEngine
from src.matching.gap_analysis import GapAnalyser

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Internal Mobility Matching",
    page_icon="🔄",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


@st.cache_data
def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load or generate datasets."""
    settings = get_settings()
    data_dir = settings.project_root / "data" / "raw"

    if not (data_dir / "employees.csv").exists():
        gen = MobilityDataGenerator(
            n_employees=settings.data.num_employees,
            n_jobs=settings.data.num_jobs,
            n_courses=settings.data.num_courses,
            seed=settings.data.seed,
        )
        data = gen.generate_all()
        gen.save_to_csv(data, data_dir)

    emp = pd.read_csv(data_dir / "employees.csv")
    jobs = pd.read_csv(data_dir / "jobs.csv")
    courses = pd.read_csv(data_dir / "courses.csv")
    return emp, jobs, courses


@st.cache_resource
def get_engine(
    _emp: pd.DataFrame,
    _jobs: pd.DataFrame,
) -> HybridMatchingEngine:
    """Initialise matching engine (cached)."""
    settings = get_settings()
    engine = HybridMatchingEngine(
        text_weight=settings.matching.text_weight,
        structured_weight=settings.matching.structured_weight,
        use_transformer=False,
        top_k=settings.matching.top_k,
    )
    engine.fit(_emp, _jobs)
    return engine


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    """Render the dashboard."""
    st.title("🔄 Internal Mobility Job Matching")
    st.markdown(
        "Find the best internal opportunities for employees "
        "using hybrid AI matching."
    )

    emp_df, jobs_df, courses_df = load_data()
    engine = get_engine(emp_df, jobs_df)
    gap_analyser = GapAnalyser(courses_df)

    # --- Sidebar ---
    st.sidebar.header("Navigation")
    page = st.sidebar.radio(
        "Page",
        ["Employee Matching", "Job Candidates", "Gap Analysis", "Overview"],
    )

    st.sidebar.markdown("---")
    st.sidebar.metric("Employees", f"{len(emp_df):,}")
    st.sidebar.metric("Open Jobs", f"{jobs_df['is_open'].sum()}")
    st.sidebar.metric("Courses", f"{len(courses_df):,}")

    if page == "Employee Matching":
        _render_employee_matching(emp_df, jobs_df, engine)
    elif page == "Job Candidates":
        _render_job_candidates(emp_df, jobs_df, engine)
    elif page == "Gap Analysis":
        _render_gap_analysis(emp_df, jobs_df, courses_df, engine, gap_analyser)
    else:
        _render_overview(emp_df, jobs_df)


def _render_employee_matching(
    emp_df: pd.DataFrame,
    jobs_df: pd.DataFrame,
    engine: HybridMatchingEngine,
) -> None:
    """Employee → Job matching page."""
    st.subheader("Find Jobs for an Employee")

    active = emp_df[emp_df["is_active"]]
    options = [
        f"{row['employee_id']} — {row['name']} ({row['department']})"
        for _, row in active.head(100).iterrows()
    ]
    selected = st.selectbox("Select Employee", options)
    if not selected:
        return

    emp_id = selected.split(" — ")[0]
    top_k = st.slider("Number of recommendations", 3, 20, 10)

    if st.button("Find Matches"):
        recs = engine.recommend_for_employee(emp_id)
        recs.matches = recs.matches[:top_k]

        if not recs.matches:
            st.warning("No matches found.")
            return

        st.markdown(
            f"**{recs.employee_name}** | "
            f"{recs.current_department} | {recs.current_level}"
        )

        for m in recs.matches:
            with st.expander(
                f"#{m.rank} {m.job_title} ({m.job_id}) — "
                f"Score: {m.final_score:.3f}"
            ):
                col1, col2, col3 = st.columns(3)
                col1.metric("Final Score", f"{m.final_score:.3f}")
                col2.metric("Text Score", f"{m.text_score:.3f}")
                col3.metric("Structured", f"{m.structured_score:.3f}")

                if m.feature_breakdown:
                    fb = m.feature_breakdown
                    fig = go.Figure(go.Bar(
                        x=[
                            fb.skill_overlap, fb.level_compatibility,
                            fb.department_affinity, fb.tenure_fitness,
                            fb.performance_bonus,
                        ],
                        y=[
                            "Skill Overlap", "Level Compat",
                            "Dept Affinity", "Tenure", "Performance",
                        ],
                        orientation="h",
                        marker_color="#4CAF50",
                    ))
                    fig.update_layout(
                        height=200,
                        margin={"t": 10, "b": 10, "l": 10, "r": 10},
                        xaxis_range=[0, 1],
                    )
                    st.plotly_chart(fig, use_container_width=True)

                if m.explanation:
                    if m.explanation.strengths:
                        st.markdown("**Strengths:** " + " | ".join(
                            m.explanation.strengths,
                        ))
                    if m.explanation.gaps:
                        st.markdown("**Gaps:** " + " | ".join(
                            m.explanation.gaps,
                        ))
                    st.info(m.explanation.summary)


def _render_job_candidates(
    emp_df: pd.DataFrame,
    jobs_df: pd.DataFrame,
    engine: HybridMatchingEngine,
) -> None:
    """Job → Candidate matching page."""
    st.subheader("Find Candidates for a Job")

    open_jobs = jobs_df[jobs_df["is_open"]]
    options = [
        f"{row['job_id']} — {row['title']} ({row['department']})"
        for _, row in open_jobs.iterrows()
    ]
    selected = st.selectbox("Select Job", options)
    if not selected:
        return

    job_id = selected.split(" — ")[0]

    if st.button("Find Candidates"):
        results = engine.recommend_for_job(job_id, top_k=15)
        if not results:
            st.warning("No candidates found.")
            return

        rows = []
        for m in results:
            emp = emp_df[emp_df["employee_id"] == m.employee_id].iloc[0]
            rows.append({
                "Rank": m.rank,
                "Employee": f"{emp['name']} ({m.employee_id})",
                "Department": emp["department"],
                "Level": emp["level"],
                "Score": round(m.final_score, 3),
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True)


def _render_gap_analysis(
    emp_df: pd.DataFrame,
    jobs_df: pd.DataFrame,
    courses_df: pd.DataFrame,
    engine: HybridMatchingEngine,
    analyser: GapAnalyser,
) -> None:
    """Gap analysis page."""
    st.subheader("Skill Gap Analysis")

    col1, col2 = st.columns(2)
    with col1:
        emp_options = [
            f"{r['employee_id']} — {r['name']}"
            for _, r in emp_df[emp_df["is_active"]].head(100).iterrows()
        ]
        emp_sel = st.selectbox("Employee", emp_options, key="gap_emp")
    with col2:
        job_options = [
            f"{r['job_id']} — {r['title']}"
            for _, r in jobs_df[jobs_df["is_open"]].iterrows()
        ]
        job_sel = st.selectbox("Target Job", job_options, key="gap_job")

    if not emp_sel or not job_sel:
        return

    emp_id = emp_sel.split(" — ")[0]
    job_id = job_sel.split(" — ")[0]

    if st.button("Analyse Gaps"):
        emp = emp_df[emp_df["employee_id"] == emp_id].iloc[0]
        job = jobs_df[jobs_df["job_id"] == job_id].iloc[0]

        emp_skills = set(str(emp["skills"]).split("|"))
        levels = analyser._parse_skill_levels(
            str(emp.get("skill_levels", "")),
        )
        req = set(str(job["required_skills"]).split("|"))
        pref = set(str(job["preferred_skills"]).split("|"))

        result = analyser.analyse(
            emp_skills, levels, req, pref, emp_id, job_id,
        )

        # KPIs
        c1, c2, c3 = st.columns(3)
        c1.metric("Match %", f"{result.match_percentage:.0f}%")
        c2.metric("Readiness", result.readiness_label.replace("_", " ").title())
        c3.metric("Training Hours", f"{result.estimated_training_hours}h")

        # Gaps table
        if result.gaps:
            st.markdown("### Skill Gaps")
            gap_rows = [{
                "Skill": g.skill,
                "Required": "Yes" if g.is_required else "No",
                "Current": g.current_level,
                "Target": g.target_level,
                "Priority": g.priority,
            } for g in result.gaps]
            st.dataframe(pd.DataFrame(gap_rows), use_container_width=True)

        # Course recommendations
        if result.recommended_courses:
            st.markdown("### Recommended Courses")
            for c in result.recommended_courses:
                st.markdown(
                    f"- **{c.title}** ({c.provider}) — "
                    f"{c.duration_hours}h, {c.difficulty} — "
                    f"Covers: {', '.join(c.skills_covered)}"
                )


def _render_overview(
    emp_df: pd.DataFrame,
    jobs_df: pd.DataFrame,
) -> None:
    """Overview dashboard page."""
    st.subheader("Workforce Overview")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Employees by Department**")
        dept_counts = emp_df["department"].value_counts().reset_index()
        dept_counts.columns = ["department", "count"]
        fig = px.bar(
            dept_counts, x="count", y="department",
            orientation="h", color="count",
            color_continuous_scale="Blues",
        )
        fig.update_layout(height=350, margin={"t": 20, "b": 20})
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("**Employees by Level**")
        level_counts = emp_df["level"].value_counts().reset_index()
        level_counts.columns = ["level", "count"]
        fig = px.pie(
            level_counts, names="level", values="count",
            hole=0.4,
        )
        fig.update_layout(height=350, margin={"t": 20, "b": 20})
        st.plotly_chart(fig, use_container_width=True)

    # Skills frequency
    st.markdown("**Top 20 Skills in Workforce**")
    all_skills: list[str] = []
    for skills_str in emp_df["skills"].dropna():
        all_skills.extend(str(skills_str).split("|"))
    skill_counts = (
        pd.Series(all_skills).value_counts().head(20).reset_index()
    )
    skill_counts.columns = ["skill", "count"]
    fig = px.bar(
        skill_counts, x="count", y="skill",
        orientation="h", color="count",
        color_continuous_scale="Greens",
    )
    fig.update_layout(height=500, margin={"t": 20, "b": 20})
    st.plotly_chart(fig, use_container_width=True)

    # Open jobs by department
    open_jobs = jobs_df[jobs_df["is_open"]]
    st.markdown("**Open Jobs by Department**")
    job_dept = open_jobs["department"].value_counts().reset_index()
    job_dept.columns = ["department", "count"]
    fig = px.bar(
        job_dept, x="department", y="count",
        color="count", color_continuous_scale="Oranges",
    )
    fig.update_layout(height=300, margin={"t": 20, "b": 20})
    st.plotly_chart(fig, use_container_width=True)


if __name__ == "__main__":
    main()
