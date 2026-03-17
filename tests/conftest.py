"""Shared test fixtures for internal mobility matching tests."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.generator import MobilityDataGenerator
from src.matching.engine import HybridMatchingEngine
from src.matching.gap_analysis import GapAnalyser


@pytest.fixture(scope="session")
def seed() -> int:
    """Reproducible seed for all tests."""
    return 99


@pytest.fixture(scope="session")
def generator(seed: int) -> MobilityDataGenerator:
    """Small data generator for testing."""
    return MobilityDataGenerator(
        n_employees=30,
        n_jobs=15,
        n_courses=20,
        seed=seed,
    )


@pytest.fixture(scope="session")
def generated_data(
    generator: MobilityDataGenerator,
) -> dict[str, pd.DataFrame]:
    """Generate all datasets once per session."""
    return generator.generate_all()


@pytest.fixture(scope="session")
def employees_df(generated_data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    return generated_data["employees"]


@pytest.fixture(scope="session")
def jobs_df(generated_data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    return generated_data["jobs"]


@pytest.fixture(scope="session")
def courses_df(generated_data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    return generated_data["courses"]


@pytest.fixture(scope="session")
def career_history_df(
    generated_data: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    return generated_data["career_history"]


@pytest.fixture(scope="session")
def engine(
    employees_df: pd.DataFrame,
    jobs_df: pd.DataFrame,
) -> HybridMatchingEngine:
    """Fitted matching engine (TF-IDF mode for speed)."""
    eng = HybridMatchingEngine(
        text_weight=0.55,
        structured_weight=0.45,
        use_transformer=False,
        top_k=10,
    )
    eng.fit(employees_df, jobs_df)
    return eng


@pytest.fixture(scope="session")
def gap_analyser(courses_df: pd.DataFrame) -> GapAnalyser:
    return GapAnalyser(courses_df)
