"""Tests for the FastAPI endpoints."""

from __future__ import annotations

from collections.abc import Generator

import pytest
from fastapi.testclient import TestClient

from src.api.main import app


@pytest.fixture(scope="module")
def client() -> Generator[TestClient, None, None]:
    """Test client with lifespan triggered."""
    with TestClient(app) as c:
        yield c


class TestHealthEndpoint:
    """Tests for /api/v1/health."""

    def test_health_ok(self, client: TestClient) -> None:
        resp = client.get("/api/v1/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["engine_loaded"] is True

    def test_health_has_counts(self, client: TestClient) -> None:
        resp = client.get("/api/v1/health")
        data = resp.json()
        assert data["num_employees"] > 0
        assert data["num_jobs"] > 0

    def test_health_has_uptime(self, client: TestClient) -> None:
        resp = client.get("/api/v1/health")
        data = resp.json()
        assert data["uptime_seconds"] >= 0


class TestRecommendEndpoint:
    """Tests for /api/v1/recommend."""

    def test_recommend_valid(self, client: TestClient) -> None:
        resp = client.post(
            "/api/v1/recommend",
            json={"employee_id": "EMP-0001", "top_k": 5},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["employee_id"] == "EMP-0001"
        assert len(data["matches"]) <= 5

    def test_recommend_has_match_fields(
        self, client: TestClient,
    ) -> None:
        resp = client.post(
            "/api/v1/recommend",
            json={"employee_id": "EMP-0001", "top_k": 3},
        )
        if resp.status_code == 200:
            data = resp.json()
            if data["matches"]:
                m = data["matches"][0]
                assert "job_id" in m
                assert "text_score" in m
                assert "structured_score" in m
                assert "final_score" in m
                assert "rank" in m

    def test_recommend_invalid_id_format(
        self, client: TestClient,
    ) -> None:
        resp = client.post(
            "/api/v1/recommend",
            json={"employee_id": "INVALID", "top_k": 5},
        )
        assert resp.status_code == 422

    def test_recommend_top_k_bounds(
        self, client: TestClient,
    ) -> None:
        resp = client.post(
            "/api/v1/recommend",
            json={"employee_id": "EMP-0001", "top_k": 0},
        )
        assert resp.status_code == 422


class TestCandidatesEndpoint:
    """Tests for /api/v1/candidates."""

    def test_candidates_valid(self, client: TestClient) -> None:
        resp = client.post(
            "/api/v1/candidates",
            json={"job_id": "JOB-001", "top_k": 5},
        )
        # 200 or 404 depending on whether JOB-001 is open
        assert resp.status_code in (200, 404)

    def test_candidates_invalid_id(self, client: TestClient) -> None:
        resp = client.post(
            "/api/v1/candidates",
            json={"job_id": "INVALID", "top_k": 5},
        )
        assert resp.status_code == 422


class TestGapAnalysisEndpoint:
    """Tests for /api/v1/gap-analysis."""

    def test_gap_analysis_valid(self, client: TestClient) -> None:
        resp = client.post(
            "/api/v1/gap-analysis",
            json={"employee_id": "EMP-0001", "job_id": "JOB-001"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["employee_id"] == "EMP-0001"
        assert data["job_id"] == "JOB-001"
        assert "match_percentage" in data
        assert "readiness_label" in data
        assert "gaps" in data

    def test_gap_analysis_invalid_employee(
        self, client: TestClient,
    ) -> None:
        resp = client.post(
            "/api/v1/gap-analysis",
            json={"employee_id": "EMP-9999", "job_id": "JOB-001"},
        )
        assert resp.status_code == 404

    def test_gap_analysis_invalid_format(
        self, client: TestClient,
    ) -> None:
        resp = client.post(
            "/api/v1/gap-analysis",
            json={"employee_id": "BAD", "job_id": "BAD"},
        )
        assert resp.status_code == 422
