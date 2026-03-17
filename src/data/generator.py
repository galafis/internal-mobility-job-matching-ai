"""Synthetic dataset generator for internal mobility matching.

Creates realistic HR data: employees with skill profiles, internal job
postings with requirements, training courses, and career history.
All data is correlated to produce meaningful matching scenarios.

Usage
-----
    python -m src.data.generator
    python -m src.data.generator --employees 1000 --jobs 150
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from faker import Faker
from loguru import logger

# ---------------------------------------------------------------------------
# Skill taxonomy — organised by domain
# ---------------------------------------------------------------------------

SKILL_DOMAINS: dict[str, list[str]] = {
    "Programming": [
        "Python", "Java", "JavaScript", "TypeScript", "SQL",
        "R", "Go", "Scala", "C++", "Rust",
    ],
    "Data & Analytics": [
        "Data Analysis", "Machine Learning", "Deep Learning",
        "Statistics", "Data Visualization", "ETL Pipelines",
        "Apache Spark", "Data Warehousing", "A/B Testing",
        "Natural Language Processing",
    ],
    "Cloud & Infra": [
        "AWS", "Azure", "GCP", "Docker", "Kubernetes",
        "Terraform", "CI/CD", "Linux Administration",
        "Microservices", "API Design",
    ],
    "Business": [
        "Project Management", "Agile/Scrum", "Strategic Planning",
        "Stakeholder Management", "Business Analysis",
        "Financial Modeling", "Risk Analysis", "Negotiation",
        "Budget Management", "Process Improvement",
    ],
    "Leadership": [
        "Team Leadership", "People Management", "Coaching",
        "Change Management", "Conflict Resolution",
        "Cross-functional Collaboration", "Mentoring",
        "Performance Management", "Executive Communication",
        "Talent Development",
    ],
    "Design & Product": [
        "UX Design", "UI Design", "Product Strategy",
        "User Research", "Wireframing", "Figma",
        "Product Roadmapping", "Design Thinking",
        "Accessibility", "Prototyping",
    ],
}

ALL_SKILLS = [s for domain in SKILL_DOMAINS.values() for s in domain]

DEPARTMENTS = [
    "Engineering", "Data Science", "Product", "Design",
    "Finance", "Human Resources", "Marketing", "Sales",
    "Operations", "Legal",
]

LEVELS = ["Junior", "Mid", "Senior", "Lead", "Manager", "Director"]
LEVEL_WEIGHTS = [0.20, 0.30, 0.25, 0.12, 0.08, 0.05]

LOCATIONS = [
    "São Paulo", "Rio de Janeiro", "Curitiba",
    "Belo Horizonte", "Remote",
]

# Department → primary skill domains
DEPT_SKILL_MAP: dict[str, list[str]] = {
    "Engineering": ["Programming", "Cloud & Infra"],
    "Data Science": ["Data & Analytics", "Programming"],
    "Product": ["Design & Product", "Business"],
    "Design": ["Design & Product"],
    "Finance": ["Business"],
    "Human Resources": ["Business", "Leadership"],
    "Marketing": ["Business", "Data & Analytics"],
    "Sales": ["Business", "Leadership"],
    "Operations": ["Business", "Cloud & Infra"],
    "Legal": ["Business"],
}

# Level → number of skills range
LEVEL_SKILL_RANGE: dict[str, tuple[int, int]] = {
    "Junior": (3, 6),
    "Mid": (5, 9),
    "Senior": (7, 12),
    "Lead": (9, 15),
    "Manager": (8, 14),
    "Director": (10, 16),
}


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------


class MobilityDataGenerator:
    """Generate synthetic internal mobility dataset."""

    def __init__(
        self,
        n_employees: int = 500,
        n_jobs: int = 80,
        n_courses: int = 120,
        seed: int = 42,
    ) -> None:
        self.n_employees = n_employees
        self.n_jobs = n_jobs
        self.n_courses = n_courses
        self.seed = seed

        self.rng = np.random.default_rng(seed)
        self.fake = Faker("pt_BR")
        self.fake.seed_instance(seed)
        # All randomness via self.rng for reproducibility

    def generate_all(
        self,
    ) -> dict[str, pd.DataFrame]:
        """Generate all datasets and return as dict of DataFrames."""
        employees = self._generate_employees()
        jobs = self._generate_jobs()
        courses = self._generate_courses()
        history = self._generate_career_history(employees)

        logger.info(
            "Generated: {} employees, {} jobs, {} courses, {} history",
            len(employees), len(jobs), len(courses), len(history),
        )
        return {
            "employees": employees,
            "jobs": jobs,
            "courses": courses,
            "career_history": history,
        }

    def save_to_csv(
        self,
        data: dict[str, pd.DataFrame],
        output_dir: str | Path,
    ) -> dict[str, Path]:
        """Save all DataFrames to CSV."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        paths: dict[str, Path] = {}
        for name, df in data.items():
            path = output_dir / f"{name}.csv"
            df.to_csv(path, index=False)
            paths[name] = path
            logger.info("Saved {} to {} ({} rows)", name, path, len(df))
        return paths

    # ----- Employees -----

    def _generate_employees(self) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for i in range(1, self.n_employees + 1):
            dept = str(self.rng.choice(DEPARTMENTS))
            level = str(self.rng.choice(LEVELS, p=LEVEL_WEIGHTS))
            tenure = round(float(self.rng.exponential(4.0)), 1)
            tenure = min(tenure, 20.0)

            skills = self._generate_employee_skills(dept, level)
            skill_levels = {
                s: str(self.rng.choice(
                    ["beginner", "intermediate", "advanced", "expert"],
                    p=self._skill_level_probs(level),
                ))
                for s in skills
            }

            # Build profile text from skills and experience
            profile_text = self._build_profile_text(
                dept, level, skills, tenure,
            )

            rows.append({
                "employee_id": f"EMP-{i:04d}",
                "name": self.fake.name(),
                "department": dept,
                "level": level,
                "tenure_years": tenure,
                "location": str(
                    self.rng.choice(LOCATIONS, p=[0.35, 0.20, 0.15, 0.10, 0.20]),
                ),
                "skills": "|".join(skills),
                "skill_levels": "|".join(
                    f"{s}:{lvl}" for s, lvl in skill_levels.items()
                ),
                "num_skills": len(skills),
                "profile_text": profile_text,
                "is_active": bool(self.rng.random() > 0.08),
                "open_to_move": bool(self.rng.random() < 0.40),
                "performance_rating": round(
                    float(np.clip(self.rng.normal(3.5, 0.7), 1.0, 5.0)), 1,
                ),
            })

        return pd.DataFrame(rows)

    def _generate_employee_skills(
        self, dept: str, level: str,
    ) -> list[str]:
        """Generate realistic skills for an employee."""
        primary_domains = DEPT_SKILL_MAP.get(dept, ["Business"])
        skill_range = LEVEL_SKILL_RANGE.get(level, (4, 8))
        n_skills = int(self.rng.integers(skill_range[0], skill_range[1] + 1))

        # 60% from primary domains, 40% from others
        n_primary = max(2, int(n_skills * 0.6))
        n_secondary = n_skills - n_primary

        primary_pool = [
            s for d in primary_domains
            for s in SKILL_DOMAINS.get(d, [])
        ]
        secondary_pool = [
            s for s in ALL_SKILLS if s not in primary_pool
        ]

        selected: list[str] = []
        if primary_pool:
            n_p = min(n_primary, len(primary_pool))
            selected.extend(
                self.rng.choice(
                    primary_pool, size=n_p, replace=False,
                ).tolist()
            )
        if secondary_pool and n_secondary > 0:
            n_s = min(n_secondary, len(secondary_pool))
            selected.extend(
                self.rng.choice(
                    secondary_pool, size=n_s, replace=False,
                ).tolist()
            )

        return selected

    def _skill_level_probs(
        self, level: str,
    ) -> list[float]:
        """Return probability distribution for skill mastery."""
        probs: dict[str, list[float]] = {
            "Junior": [0.40, 0.40, 0.15, 0.05],
            "Mid": [0.15, 0.40, 0.30, 0.15],
            "Senior": [0.05, 0.20, 0.45, 0.30],
            "Lead": [0.05, 0.15, 0.40, 0.40],
            "Manager": [0.05, 0.20, 0.40, 0.35],
            "Director": [0.05, 0.10, 0.35, 0.50],
        }
        return probs.get(level, [0.25, 0.25, 0.25, 0.25])

    def _build_profile_text(
        self,
        dept: str,
        level: str,
        skills: list[str],
        tenure: float,
    ) -> str:
        """Build a natural-language profile summary."""
        skill_str = ", ".join(skills[:5])
        extra = f" and {len(skills) - 5} more" if len(skills) > 5 else ""
        return (
            f"{level} professional in {dept} with {tenure:.1f} years "
            f"of experience. Core competencies: {skill_str}{extra}. "
            f"Seeking growth opportunities in {dept} and related areas."
        )

    # ----- Jobs -----

    def _generate_jobs(self) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for i in range(1, self.n_jobs + 1):
            dept = str(self.rng.choice(DEPARTMENTS))
            level = str(self.rng.choice(
                LEVELS[1:],  # no Junior postings for internal mobility
                p=[0.30, 0.30, 0.20, 0.12, 0.08],
            ))

            required = self._generate_job_skills(dept, level, "required")
            preferred = self._generate_job_skills(dept, level, "preferred")
            # Remove overlap
            preferred = [s for s in preferred if s not in required]

            description = self._build_job_description(
                dept, level, required, preferred,
            )

            rows.append({
                "job_id": f"JOB-{i:03d}",
                "title": self._generate_job_title(dept, level),
                "department": dept,
                "level": level,
                "location": str(
                    self.rng.choice(LOCATIONS, p=[0.35, 0.20, 0.15, 0.10, 0.20]),
                ),
                "required_skills": "|".join(required),
                "preferred_skills": "|".join(preferred),
                "num_required": len(required),
                "num_preferred": len(preferred),
                "description": description,
                "min_tenure_years": round(
                    float(self.rng.uniform(0.5, 3.0)), 1,
                ),
                "is_open": bool(self.rng.random() > 0.15),
                "posted_date": self.fake.date_between(
                    start_date=dt.date(2024, 6, 1),
                    end_date=dt.date(2025, 3, 1),
                ).isoformat(),
            })

        return pd.DataFrame(rows)

    def _generate_job_skills(
        self,
        dept: str,
        level: str,
        skill_type: str,
    ) -> list[str]:
        """Generate required or preferred skills for a job."""
        primary_domains = DEPT_SKILL_MAP.get(dept, ["Business"])
        pool = [
            s for d in primary_domains
            for s in SKILL_DOMAINS.get(d, [])
        ]

        if skill_type == "required":
            n = int(self.rng.integers(3, 7))
        else:
            n = int(self.rng.integers(2, 5))
            # Preferred can include cross-domain
            extra = [s for s in ALL_SKILLS if s not in pool]
            n_extra = min(5, len(extra))
            pool = pool + self.rng.choice(
                extra, size=n_extra, replace=False,
            ).tolist()

        n = min(n, len(pool))
        result: list[str] = self.rng.choice(pool, size=n, replace=False).tolist()
        return result

    def _generate_job_title(self, dept: str, level: str) -> str:
        """Generate a realistic job title."""
        titles: dict[str, list[str]] = {
            "Engineering": [
                "Software Engineer", "Backend Developer",
                "Platform Engineer", "DevOps Engineer",
            ],
            "Data Science": [
                "Data Scientist", "ML Engineer",
                "Analytics Engineer", "Data Analyst",
            ],
            "Product": [
                "Product Manager", "Product Owner",
                "Technical Product Manager",
            ],
            "Design": [
                "UX Designer", "Product Designer",
                "Design Lead",
            ],
            "Finance": [
                "Financial Analyst", "FP&A Analyst",
                "Finance Manager",
            ],
            "Human Resources": [
                "HR Business Partner", "People Analyst",
                "Talent Acquisition Specialist",
            ],
            "Marketing": [
                "Marketing Analyst", "Growth Manager",
                "Digital Marketing Specialist",
            ],
            "Sales": [
                "Sales Executive", "Account Manager",
                "Business Development Representative",
            ],
            "Operations": [
                "Operations Analyst", "Process Engineer",
                "Supply Chain Analyst",
            ],
            "Legal": [
                "Legal Counsel", "Compliance Analyst",
                "Contract Specialist",
            ],
        }
        dept_titles = titles.get(dept, ["Specialist"])
        base = str(self.rng.choice(dept_titles))
        if level in ("Lead", "Manager", "Director"):
            base = f"{level} {base.split()[-1]}"
        elif level == "Senior":
            base = f"Senior {base}"
        return base

    def _build_job_description(
        self,
        dept: str,
        level: str,
        required: list[str],
        preferred: list[str],
    ) -> str:
        """Build job description text."""
        req_str = ", ".join(required)
        pref_str = ", ".join(preferred) if preferred else "none specified"
        return (
            f"{level}-level position in {dept}. "
            f"We are looking for a professional with strong skills in "
            f"{req_str}. "
            f"Nice to have: {pref_str}. "
            f"This role involves cross-functional collaboration "
            f"and growth opportunities within the organisation."
        )

    # ----- Courses -----

    def _generate_courses(self) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for i in range(1, self.n_courses + 1):
            # Each course teaches 1-3 skills
            n_skills = int(self.rng.integers(1, 4))
            taught_skills = self.rng.choice(
                ALL_SKILLS, size=n_skills, replace=False,
            ).tolist()
            primary = taught_skills[0]

            duration_hours = int(self.rng.choice(
                [4, 8, 16, 24, 40, 60, 80],
                p=[0.10, 0.20, 0.25, 0.20, 0.15, 0.07, 0.03],
            ))

            difficulty = str(self.rng.choice(
                ["beginner", "intermediate", "advanced"],
                p=[0.30, 0.45, 0.25],
            ))

            rows.append({
                "course_id": f"CRS-{i:03d}",
                "title": f"{difficulty.title()} {primary}",
                "skills_taught": "|".join(taught_skills),
                "difficulty": difficulty,
                "duration_hours": duration_hours,
                "provider": str(self.rng.choice([
                    "Internal Academy", "Coursera", "Udemy",
                    "LinkedIn Learning", "AWS Training",
                    "Google Cloud Skills", "DataCamp",
                ])),
                "rating": round(
                    float(np.clip(self.rng.normal(4.0, 0.5), 2.0, 5.0)),
                    1,
                ),
                "is_active": bool(self.rng.random() > 0.10),
            })

        return pd.DataFrame(rows)

    # ----- Career History -----

    def _generate_career_history(
        self, employees: pd.DataFrame,
    ) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        record_id = 1

        for _, emp in employees.iterrows():
            # 1-4 past roles per employee
            n_roles = int(self.rng.integers(1, 5))
            tenure = float(emp["tenure_years"])
            current_dept = emp["department"]
            current_level = emp["level"]

            for j in range(n_roles):
                if j == n_roles - 1:
                    role_dept = current_dept
                    role_level = current_level
                else:
                    role_dept = str(self.rng.choice(DEPARTMENTS))
                    idx = max(0, LEVELS.index(current_level) - (n_roles - j))
                    role_level = LEVELS[max(0, idx)]

                years_ago = tenure * (n_roles - j) / n_roles
                start_date = dt.date.today() - dt.timedelta(
                    days=int(years_ago * 365),
                )

                rows.append({
                    "history_id": f"HIS-{record_id:05d}",
                    "employee_id": emp["employee_id"],
                    "department": role_dept,
                    "level": role_level,
                    "start_date": start_date.isoformat(),
                    "is_current": j == n_roles - 1,
                })
                record_id += 1

        return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    """Generate synthetic data from the command line."""
    parser = argparse.ArgumentParser(
        description="Generate synthetic internal mobility dataset",
    )
    parser.add_argument("--employees", type=int, default=500)
    parser.add_argument("--jobs", type=int, default=80)
    parser.add_argument("--courses", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=str,
        default=str(
            Path(__file__).resolve().parent.parent.parent / "data" / "raw",
        ),
    )
    args = parser.parse_args(argv)

    gen = MobilityDataGenerator(
        n_employees=args.employees,
        n_jobs=args.jobs,
        n_courses=args.courses,
        seed=args.seed,
    )
    data = gen.generate_all()
    gen.save_to_csv(data, args.output)


if __name__ == "__main__":
    main(sys.argv[1:])
