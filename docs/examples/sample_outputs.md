# Sample Outputs

## 1. Employee Recommendation

**Request:**
```json
POST /api/v1/recommend
{
  "employee_id": "EMP-0001",
  "top_k": 3
}
```

**Response:**
```json
{
  "employee_id": "EMP-0001",
  "employee_name": "Ana Silva",
  "current_department": "Engineering",
  "current_level": "Senior",
  "matches": [
    {
      "job_id": "JOB-012",
      "job_title": "Senior Software Engineer",
      "text_score": 0.8234,
      "structured_score": 0.7891,
      "final_score": 0.8080,
      "rank": 1,
      "features": {
        "skill_overlap": 0.7000,
        "level_compatibility": 1.0000,
        "department_affinity": 1.0000,
        "tenure_fitness": 1.0000,
        "performance_bonus": 0.8750
      },
      "explanation": {
        "strengths": [
          "Matches 4/5 required skills: Python, Docker, SQL, AWS",
          "Level is well-aligned with the position",
          "Same department — smooth transition",
          "Strong performance track record"
        ],
        "gaps": [
          "Missing 1 required skills: Kubernetes"
        ],
        "summary": "Strong match with high alignment"
      }
    },
    {
      "job_id": "JOB-045",
      "job_title": "Lead Engineer",
      "text_score": 0.7156,
      "structured_score": 0.6823,
      "final_score": 0.7006,
      "rank": 2,
      "features": {
        "skill_overlap": 0.5600,
        "level_compatibility": 0.8500,
        "department_affinity": 1.0000,
        "tenure_fitness": 1.0000,
        "performance_bonus": 0.8750
      },
      "explanation": {
        "strengths": [
          "Matches 3/5 required skills: Python, SQL, Docker",
          "Level is well-aligned with the position",
          "Same department — smooth transition"
        ],
        "gaps": [
          "Missing 2 required skills: Kubernetes, Terraform"
        ],
        "summary": "Moderate match with development potential"
      }
    }
  ]
}
```

## 2. Gap Analysis

**Request:**
```json
POST /api/v1/gap-analysis
{
  "employee_id": "EMP-0001",
  "job_id": "JOB-012"
}
```

**Response:**
```json
{
  "employee_id": "EMP-0001",
  "job_id": "JOB-012",
  "match_percentage": 80.0,
  "readiness_label": "near_ready",
  "gaps": [
    {
      "skill": "Kubernetes",
      "is_required": true,
      "current_level": "none",
      "target_level": "intermediate",
      "priority": "critical"
    }
  ],
  "recommended_courses": [
    {
      "course_id": "CRS-045",
      "title": "Intermediate Kubernetes",
      "skills_covered": ["Kubernetes"],
      "difficulty": "intermediate",
      "duration_hours": 24,
      "provider": "Internal Academy",
      "rating": 4.3,
      "relevance_score": 3.0
    }
  ],
  "estimated_training_hours": 24
}
```

## 3. Job Candidates

**Request:**
```json
POST /api/v1/candidates
{
  "job_id": "JOB-012",
  "top_k": 5
}
```

**Response:**
```json
{
  "job_id": "JOB-012",
  "candidates": [
    {
      "employee_id": "EMP-0001",
      "text_score": 0.8234,
      "structured_score": 0.7891,
      "final_score": 0.8080,
      "rank": 1
    },
    {
      "employee_id": "EMP-0157",
      "text_score": 0.7890,
      "structured_score": 0.7234,
      "final_score": 0.7595,
      "rank": 2
    }
  ]
}
```

## 4. Health Check

```json
GET /api/v1/health

{
  "status": "ok",
  "engine_loaded": true,
  "num_employees": 500,
  "num_jobs": 80,
  "uptime_seconds": 42.3
}
```
