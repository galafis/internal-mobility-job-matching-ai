"""FastAPI application factory for the Internal Mobility Matching service."""

from __future__ import annotations

import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI
from loguru import logger

from src.api.routes import router
from src.config.settings import get_settings
from src.data.generator import MobilityDataGenerator
from src.matching.engine import HybridMatchingEngine
from src.matching.gap_analysis import GapAnalyser


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Load data and initialise matching engine on startup."""
    settings = get_settings()
    data_dir = settings.project_root / "data" / "raw"

    # Generate data if not present
    if not (data_dir / "employees.csv").exists():
        logger.info("Generating synthetic dataset...")
        gen = MobilityDataGenerator(
            n_employees=settings.data.num_employees,
            n_jobs=settings.data.num_jobs,
            n_courses=settings.data.num_courses,
            seed=settings.data.seed,
        )
        data = gen.generate_all()
        gen.save_to_csv(data, data_dir)

    # Load data
    employees_df = pd.read_csv(data_dir / "employees.csv")
    jobs_df = pd.read_csv(data_dir / "jobs.csv")
    courses_df = pd.read_csv(data_dir / "courses.csv")

    # Initialise engine
    engine = HybridMatchingEngine(
        text_weight=settings.matching.text_weight,
        structured_weight=settings.matching.structured_weight,
        embedding_model=settings.matching.embedding_model,
        use_transformer=False,  # TF-IDF for fast startup
        top_k=settings.matching.top_k,
    )
    engine.fit(employees_df, jobs_df)

    app.state.start_time = time.time()
    app.state.engine = engine
    app.state.gap_analyser = GapAnalyser(courses_df)
    app.state.employees_df = employees_df
    app.state.jobs_df = jobs_df
    app.state.courses_df = courses_df

    logger.info("Matching engine ready")
    yield
    logger.info("Shutting down matching service")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="Internal Mobility Job Matching",
        description=(
            "Hybrid matching engine for internal job recommendations "
            "with gap analysis and explainable scores"
        ),
        version="1.0.0",
        lifespan=lifespan,
    )
    app.include_router(router)
    return app


app = create_app()
