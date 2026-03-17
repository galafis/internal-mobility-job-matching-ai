# Architecture Overview

## System Design

The Internal Mobility Job Matching system uses a **hybrid matching architecture** combining semantic text similarity with structured feature scoring to recommend internal job opportunities for employees.

## Components

### 1. Data Layer (`src/data/`)
- **Generator**: Creates synthetic HR datasets (employees, jobs, courses, career history)
- Realistic skill taxonomy with 6 domains and 60 skills
- Department-skill correlations and level-based skill distributions

### 2. Matching Engine (`src/matching/`)
- **Embeddings**: Semantic text encoding via sentence-transformers (with TF-IDF fallback)
- **Features**: Structured scoring — skill overlap, level compatibility, department affinity, tenure fitness, performance bonus
- **Engine**: Hybrid combination (default: 55% text + 45% structured), ranked recommendations with explanations
- **Gap Analysis**: Skill gap identification, readiness assessment, course recommendations

### 3. Evaluation (`src/evaluation/`)
- Synthetic ground-truth generation from skill overlap + level compatibility
- IR metrics: Precision@K, Recall@K, NDCG@K, MRR

### 4. API (`src/api/`)
- FastAPI with async lifespan for model loading
- Endpoints: `/health`, `/recommend`, `/candidates`, `/gap-analysis`
- Pydantic v2 request/response validation

### 5. Dashboard (`src/dashboard/`)
- Streamlit interactive UI with 4 pages
- Employee matching, job candidates, gap analysis, workforce overview

## Data Flow

```
Employees CSV ──┐
                 ├──→ EmbeddingEngine ──→ Text Similarity Matrix
Jobs CSV ────────┘                              │
        │                                       │
        └──→ StructuredScorer ──→ Feature Scores │
                                       │        │
                              HybridMatchingEngine
                                       │
                         ┌─────────────┼────────────┐
                         │             │            │
                    API Routes    Dashboard    Evaluator
```

## Configuration

All settings use Pydantic BaseSettings with environment variable support:
- `DATA_*`: Dataset generation parameters
- `MATCHING_*`: Engine weights and model selection
- `API_*`: Server host, port, debug mode

## Deployment

Docker Compose with 2 services:
- **api** (port 8000): FastAPI matching service
- **dashboard** (port 8501): Streamlit interactive UI

Shared data volume ensures both services use the same generated dataset.
