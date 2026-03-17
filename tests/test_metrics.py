"""Tests for the evaluation metrics module."""

from __future__ import annotations

from src.evaluation.metrics import (
    AggregateMetrics,
    MatchingEvaluator,
    RankingMetrics,
)


class TestMatchingEvaluator:
    """Tests for MatchingEvaluator."""

    def test_precision_at_k_all_relevant(self) -> None:
        ranked = ["a", "b", "c"]
        relevant = {"a", "b", "c"}
        assert MatchingEvaluator._precision_at_k(ranked, relevant) == 1.0

    def test_precision_at_k_none_relevant(self) -> None:
        ranked = ["x", "y", "z"]
        relevant = {"a", "b", "c"}
        assert MatchingEvaluator._precision_at_k(ranked, relevant) == 0.0

    def test_precision_at_k_partial(self) -> None:
        ranked = ["a", "x", "b"]
        relevant = {"a", "b", "c"}
        result = MatchingEvaluator._precision_at_k(ranked, relevant)
        assert abs(result - 2 / 3) < 0.01

    def test_precision_at_k_empty(self) -> None:
        assert MatchingEvaluator._precision_at_k([], {"a"}) == 0.0

    def test_recall_at_k_all_found(self) -> None:
        ranked = ["a", "b", "c"]
        relevant = {"a", "b", "c"}
        assert MatchingEvaluator._recall_at_k(ranked, relevant) == 1.0

    def test_recall_at_k_partial(self) -> None:
        ranked = ["a", "x"]
        relevant = {"a", "b", "c"}
        result = MatchingEvaluator._recall_at_k(ranked, relevant)
        assert abs(result - 1 / 3) < 0.01

    def test_recall_at_k_empty_relevant(self) -> None:
        assert MatchingEvaluator._recall_at_k(["a"], set()) == 0.0

    def test_ndcg_perfect_ranking(self) -> None:
        ranked = ["a", "b", "c"]
        relevant = {"a", "b", "c"}
        assert MatchingEvaluator._ndcg_at_k(ranked, relevant) == 1.0

    def test_ndcg_worst_ranking(self) -> None:
        ranked = ["x", "y", "z"]
        relevant = {"a", "b", "c"}
        assert MatchingEvaluator._ndcg_at_k(ranked, relevant) == 0.0

    def test_ndcg_partial_ranking(self) -> None:
        ranked = ["x", "a", "b"]
        relevant = {"a", "b"}
        result = MatchingEvaluator._ndcg_at_k(ranked, relevant)
        assert 0.0 < result < 1.0

    def test_ndcg_empty(self) -> None:
        assert MatchingEvaluator._ndcg_at_k([], {"a"}) == 0.0

    def test_mrr_first_position(self) -> None:
        ranked = ["a", "b", "c"]
        relevant = {"a"}
        assert MatchingEvaluator._mrr(ranked, relevant) == 1.0

    def test_mrr_second_position(self) -> None:
        ranked = ["x", "a", "b"]
        relevant = {"a"}
        assert MatchingEvaluator._mrr(ranked, relevant) == 0.5

    def test_mrr_no_hit(self) -> None:
        ranked = ["x", "y", "z"]
        relevant = {"a"}
        assert MatchingEvaluator._mrr(ranked, relevant) == 0.0

    def test_evaluate_aggregation(self) -> None:
        evaluator = MatchingEvaluator(k=3)
        ranked_results = {
            "emp1": ["a", "b", "c"],
            "emp2": ["x", "a", "y"],
        }
        ground_truth = {
            "emp1": {"a", "b"},
            "emp2": {"a", "b"},
        }
        result = evaluator.evaluate(ranked_results, ground_truth)
        assert isinstance(result, AggregateMetrics)
        assert result.num_queries == 2
        assert result.k == 3
        assert 0.0 <= result.mean_precision_at_k <= 1.0
        assert 0.0 <= result.mean_recall_at_k <= 1.0
        assert 0.0 <= result.mean_ndcg_at_k <= 1.0
        assert 0.0 <= result.mean_mrr <= 1.0

    def test_evaluate_per_query(self) -> None:
        evaluator = MatchingEvaluator(k=2)
        ranked_results = {"emp1": ["a", "b"]}
        ground_truth = {"emp1": {"a", "b"}}
        result = evaluator.evaluate(ranked_results, ground_truth)
        assert len(result.per_query) == 1
        assert isinstance(result.per_query[0], RankingMetrics)

    def test_evaluate_empty(self) -> None:
        evaluator = MatchingEvaluator(k=5)
        result = evaluator.evaluate({}, {})
        assert result.num_queries == 0

    def test_evaluate_no_relevant(self) -> None:
        evaluator = MatchingEvaluator(k=3)
        ranked_results = {"emp1": ["a", "b"]}
        ground_truth = {"emp1": set()}
        result = evaluator.evaluate(ranked_results, ground_truth)
        assert result.num_queries == 0

    def test_generate_ground_truth(
        self,
        employees_df,
        jobs_df,
    ) -> None:
        evaluator = MatchingEvaluator(k=5)
        gt = evaluator.generate_ground_truth(employees_df, jobs_df)
        assert isinstance(gt, dict)
        assert len(gt) > 0
        for _emp_id, relevant_jobs in gt.items():
            assert isinstance(relevant_jobs, set)
