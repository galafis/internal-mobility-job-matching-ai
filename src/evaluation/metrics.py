"""Information retrieval metrics for evaluating matching quality.

Implements precision@k, recall@k, NDCG@k, and MRR using synthetic
ground-truth relevance labels derived from skill overlap.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from loguru import logger


@dataclass
class RankingMetrics:
    """Metrics for a single query (employee)."""

    employee_id: str
    precision_at_k: float
    recall_at_k: float
    ndcg_at_k: float
    mrr: float
    k: int


@dataclass
class AggregateMetrics:
    """Aggregated metrics across all queries."""

    mean_precision_at_k: float = 0.0
    mean_recall_at_k: float = 0.0
    mean_ndcg_at_k: float = 0.0
    mean_mrr: float = 0.0
    num_queries: int = 0
    k: int = 0
    per_query: list[RankingMetrics] = field(default_factory=list)


class MatchingEvaluator:
    """Evaluate matching quality using IR metrics."""

    def __init__(self, k: int = 10) -> None:
        self.k = k

    def generate_ground_truth(
        self,
        employees_df: pd.DataFrame,
        jobs_df: pd.DataFrame,
        relevance_threshold: float = 0.3,
    ) -> dict[str, set[str]]:
        """Generate synthetic ground-truth relevance labels.

        A job is "relevant" to an employee if their skill overlap ratio
        exceeds the threshold and level is compatible.
        """
        ground_truth: dict[str, set[str]] = {}

        level_order = {
            "Junior": 0, "Mid": 1, "Senior": 2,
            "Lead": 3, "Manager": 4, "Director": 5,
        }

        for _, emp in employees_df.iterrows():
            emp_id = emp["employee_id"]
            emp_skills = set(str(emp["skills"]).split("|"))
            emp_level_idx = level_order.get(emp["level"], 1)
            relevant_jobs: set[str] = set()

            for _, job in jobs_df[jobs_df["is_open"]].iterrows():
                req_skills = set(str(job["required_skills"]).split("|"))
                if not req_skills:
                    continue

                overlap = len(emp_skills & req_skills) / len(req_skills)
                job_level_idx = level_order.get(job["level"], 1)
                level_diff = abs(job_level_idx - emp_level_idx)

                if overlap >= relevance_threshold and level_diff <= 2:
                    relevant_jobs.add(job["job_id"])

            ground_truth[emp_id] = relevant_jobs

        logger.info(
            "Ground truth generated: {} employees, avg {:.1f} relevant jobs",
            len(ground_truth),
            np.mean([len(v) for v in ground_truth.values()]),
        )
        return ground_truth

    def evaluate(
        self,
        ranked_results: dict[str, list[str]],
        ground_truth: dict[str, set[str]],
    ) -> AggregateMetrics:
        """Evaluate ranked results against ground truth."""
        per_query: list[RankingMetrics] = []

        for emp_id, ranked_jobs in ranked_results.items():
            relevant = ground_truth.get(emp_id, set())
            if not relevant:
                continue

            top_k = ranked_jobs[: self.k]
            metrics = RankingMetrics(
                employee_id=emp_id,
                precision_at_k=self._precision_at_k(top_k, relevant),
                recall_at_k=self._recall_at_k(top_k, relevant),
                ndcg_at_k=self._ndcg_at_k(top_k, relevant),
                mrr=self._mrr(ranked_jobs, relevant),
                k=self.k,
            )
            per_query.append(metrics)

        if not per_query:
            return AggregateMetrics(k=self.k)

        return AggregateMetrics(
            mean_precision_at_k=round(
                float(np.mean([m.precision_at_k for m in per_query])), 4,
            ),
            mean_recall_at_k=round(
                float(np.mean([m.recall_at_k for m in per_query])), 4,
            ),
            mean_ndcg_at_k=round(
                float(np.mean([m.ndcg_at_k for m in per_query])), 4,
            ),
            mean_mrr=round(
                float(np.mean([m.mrr for m in per_query])), 4,
            ),
            num_queries=len(per_query),
            k=self.k,
            per_query=per_query,
        )

    @staticmethod
    def _precision_at_k(
        ranked: list[str],
        relevant: set[str],
    ) -> float:
        """Fraction of top-k results that are relevant."""
        if not ranked:
            return 0.0
        hits = sum(1 for item in ranked if item in relevant)
        return round(hits / len(ranked), 4)

    @staticmethod
    def _recall_at_k(
        ranked: list[str],
        relevant: set[str],
    ) -> float:
        """Fraction of relevant items found in top-k."""
        if not relevant:
            return 0.0
        hits = sum(1 for item in ranked if item in relevant)
        return round(hits / len(relevant), 4)

    @staticmethod
    def _ndcg_at_k(
        ranked: list[str],
        relevant: set[str],
    ) -> float:
        """Normalised Discounted Cumulative Gain at k."""
        if not ranked or not relevant:
            return 0.0

        dcg = 0.0
        for i, item in enumerate(ranked):
            if item in relevant:
                dcg += 1.0 / np.log2(i + 2)  # i+2 because rank starts at 1

        # Ideal DCG
        n_relevant = min(len(relevant), len(ranked))
        idcg = sum(1.0 / np.log2(i + 2) for i in range(n_relevant))

        if idcg == 0:
            return 0.0
        return round(float(dcg / idcg), 4)

    @staticmethod
    def _mrr(
        ranked: list[str],
        relevant: set[str],
    ) -> float:
        """Mean Reciprocal Rank — reciprocal rank of first hit."""
        for i, item in enumerate(ranked):
            if item in relevant:
                return round(1.0 / (i + 1), 4)
        return 0.0
