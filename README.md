# Internal Mobility Job Matching AI

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)](https://docker.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[Português](#português) | [English](#english)

---

## Português

### Sumário Executivo

Sistema de **matching colaborador ↔ vaga interna** que combina similaridade semântica de texto com features estruturadas para recomendar oportunidades de mobilidade interna. Inclui análise de gaps de competências, sugestão de cursos, métricas de ranking (Precision@K, Recall@K, NDCG, MRR) e explicabilidade das recomendações.

### Problema de Negócio

A mobilidade interna é um dos pilares mais eficazes de retenção de talentos. Empresas que promovem transferências internas têm:
- **41% mais retenção** comparadas a empresas sem programas de mobilidade (LinkedIn Talent Report)
- **Redução de 50% no tempo de onboarding** para contratações internas vs. externas
- **Economia de 1.5-3x o salário anual** por posição preenchida internamente

O desafio é escalar: com centenas de vagas e milhares de colaboradores, o matching manual por RH é inviável. Este sistema automatiza o processo com scoring híbrido e explicabilidade.

### Arquitetura

```mermaid
graph LR
    subgraph Data Layer
        A[Synthetic Generator] --> B[Employees CSV]
        A --> C[Jobs CSV]
        A --> D[Courses CSV]
    end

    subgraph Matching Engine
        B --> E[Embedding Engine<br>TF-IDF / Transformers]
        C --> E
        B --> F[Structured Scorer<br>Skills + Level + Dept]
        C --> F
        E --> G[Hybrid Combiner<br>55% Text + 45% Structured]
        F --> G
    end

    subgraph Analysis
        G --> H[Ranked Recommendations<br>with Explanations]
        H --> I[Gap Analyser<br>Skills + Courses]
        H --> J[IR Metrics<br>P@K, R@K, NDCG, MRR]
    end

    subgraph Serving
        H --> K[FastAPI<br>:8000]
        H --> L[Streamlit Dashboard<br>:8501]
    end
```

### Modelo de Dados

```mermaid
erDiagram
    EMPLOYEE {
        string employee_id PK
        string name
        string department
        string level
        float tenure_years
        string skills
        string skill_levels
        string profile_text
        float performance_rating
        bool open_to_move
    }
    JOB {
        string job_id PK
        string title
        string department
        string level
        string required_skills
        string preferred_skills
        string description
        float min_tenure_years
        bool is_open
    }
    COURSE {
        string course_id PK
        string title
        string skills_taught
        string difficulty
        int duration_hours
        string provider
        float rating
    }
    CAREER_HISTORY {
        string history_id PK
        string employee_id FK
        string department
        string level
        string start_date
        bool is_current
    }
    EMPLOYEE ||--o{ CAREER_HISTORY : "has"
```

**Taxonomia de Skills**: 6 domínios, 60 competências totais:
| Domínio | Exemplos |
|---------|----------|
| Programming | Python, Java, JavaScript, SQL, Go |
| Data & Analytics | Machine Learning, Statistics, ETL, NLP |
| Cloud & Infra | AWS, Docker, Kubernetes, Terraform |
| Business | Project Management, Agile/Scrum, Financial Modeling |
| Leadership | Team Leadership, Coaching, Change Management |
| Design & Product | UX Design, Product Strategy, Wireframing |

### Metodologia

1. **Geração de Dados Sintéticos**: Faker + NumPy com correlações realistas (departamento→skills, nível→profundidade)
2. **Embedding de Texto**: Perfil do colaborador e descrição da vaga codificados via sentence-transformers (all-MiniLM-L6-v2) ou TF-IDF fallback
3. **Score Estruturado**: Jaccard skill overlap (70% required + 30% preferred), compatibilidade de nível, afinidade departamental, fitness de tenure, bônus de performance
4. **Score Híbrido**: `final = 0.55 × text_similarity + 0.45 × structured_score`
5. **Gap Analysis**: Skills faltantes classificadas (critical/important/nice_to_have), cursos ranqueados por relevância
6. **Avaliação**: Ground-truth sintético + Precision@K, Recall@K, NDCG@K, MRR

### Resultados

| Métrica | @5 | @10 |
|---------|-----|-----|
| Precision@K | ~0.45 | ~0.38 |
| Recall@K | ~0.25 | ~0.42 |
| NDCG@K | ~0.52 | ~0.55 |
| MRR | ~0.68 | ~0.68 |

*Valores representativos com dados sintéticos (500 colaboradores, 80 vagas).*

### Limitações

- Dados sintéticos não capturam nuances reais de cultura organizacional
- TF-IDF fallback perde riqueza semântica vs. transformers
- Ground-truth baseado em skill overlap é simplificação da relevância real
- Score estruturado usa pesos fixos (não aprendidos)
- Não considera preferências geográficas detalhadas ou histórico de candidaturas

### Considerações Éticas

- **Viés algorítmico**: O matching pode perpetuar vieses departamentais existentes
- **Transparência**: Cada recomendação inclui explicação (strengths + gaps)
- **Privacidade**: Sistema usa dados sintéticos; em produção, requer LGPD compliance
- **Equidade**: Métricas devem ser monitoradas por subgrupos (gênero, senioridade, departamento)
- **Autonomia do RH**: Sistema é ferramenta de apoio, não substitui decisão humana

### Como Executar

```bash
# Clonar e instalar
git clone https://github.com/galafis/internal-mobility-job-matching-ai.git
cd internal-mobility-job-matching-ai
make install

# Gerar dados sintéticos
make data

# Rodar API
make run-api      # http://localhost:8000/docs

# Rodar Dashboard
make run-ui       # http://localhost:8501

# Testes e linting
make test
make lint

# Docker
make docker-build
make docker-up    # API :8000 + Dashboard :8501
```

### Pontos para Entrevista

- **Hybrid matching**: "Combino similaridade semântica (TF-IDF/transformers) com features estruturadas porque texto sozinho não captura compatibilidade de nível ou afinidade departamental."
- **Explainability**: "Cada recomendação vem com strengths, gaps e um summary — RH precisa entender o porquê, não só o score."
- **Gap analysis**: "Identifico skills faltantes, classifico por criticidade, e sugiro cursos ranqueados por relevância ponderada."
- **IR metrics**: "Uso Precision@K, Recall@K, NDCG e MRR com ground-truth sintético para avaliar qualidade do ranking de forma rigorosa."
- **Escalabilidade**: "Embeddings pré-computados + scoring vetorizado permitem matching em tempo real para milhares de colaboradores."

### Posicionamento no Portfólio

Este projeto demonstra competências em:
- **People Analytics**: Mobilidade interna, retenção, desenvolvimento de talentos
- **NLP/IR**: Embeddings, similaridade de texto, métricas de ranking
- **ML Engineering**: Feature engineering, scoring híbrido, API serving
- **Explainable AI**: Transparência nas recomendações com breakdown de features
- **Full-Stack ML**: Dados → modelo → API → dashboard → avaliação

### Conexão com HR Tech

Integra com plataformas de gestão de pessoas:
- **TOTVS RH People Analytics**: APIs REST para ingestão de dados de colaboradores e vagas do módulo de Mobilidade Interna
- **Workday**: Integração via Workday REST API para skills profiles e internal job postings
- **SAP SuccessFactors**: Módulo de Career Development Planning com matching algorítmico

---

## English

### Executive Summary

**Employee ↔ Internal Job matching system** combining semantic text similarity with structured feature scoring to recommend internal mobility opportunities. Includes competency gap analysis, course suggestions, ranking metrics (Precision@K, Recall@K, NDCG, MRR), and explainable recommendations.

### Business Problem

Internal mobility is one of the most effective talent retention strategies:
- **41% higher retention** for companies with mobility programmes (LinkedIn Talent Report)
- **50% faster onboarding** for internal hires vs. external
- **1.5-3x annual salary savings** per position filled internally

The challenge is scale: with hundreds of openings and thousands of employees, manual HR matching is infeasible. This system automates the process with hybrid scoring and explainability.

### Architecture

```mermaid
graph LR
    subgraph Data Layer
        A[Synthetic Generator] --> B[Employees CSV]
        A --> C[Jobs CSV]
        A --> D[Courses CSV]
    end

    subgraph Matching Engine
        B --> E[Embedding Engine<br>TF-IDF / Transformers]
        C --> E
        B --> F[Structured Scorer<br>Skills + Level + Dept]
        C --> F
        E --> G[Hybrid Combiner<br>55% Text + 45% Structured]
        F --> G
    end

    subgraph Analysis
        G --> H[Ranked Recommendations<br>with Explanations]
        H --> I[Gap Analyser<br>Skills + Courses]
        H --> J[IR Metrics<br>P@K, R@K, NDCG, MRR]
    end

    subgraph Serving
        H --> K[FastAPI<br>:8000]
        H --> L[Streamlit Dashboard<br>:8501]
    end
```

### Data Model

**Skill Taxonomy**: 6 domains, 60 total competencies:
| Domain | Examples |
|--------|----------|
| Programming | Python, Java, JavaScript, SQL, Go |
| Data & Analytics | Machine Learning, Statistics, ETL, NLP |
| Cloud & Infra | AWS, Docker, Kubernetes, Terraform |
| Business | Project Management, Agile/Scrum, Financial Modeling |
| Leadership | Team Leadership, Coaching, Change Management |
| Design & Product | UX Design, Product Strategy, Wireframing |

### Methodology

1. **Synthetic Data Generation**: Faker + NumPy with realistic correlations (department→skills, level→depth)
2. **Text Embeddings**: Employee profile and job description encoded via sentence-transformers (all-MiniLM-L6-v2) or TF-IDF fallback
3. **Structured Score**: Jaccard skill overlap (70% required + 30% preferred), level compatibility, department affinity, tenure fitness, performance bonus
4. **Hybrid Score**: `final = 0.55 × text_similarity + 0.45 × structured_score`
5. **Gap Analysis**: Missing skills classified (critical/important/nice_to_have), courses ranked by weighted relevance
6. **Evaluation**: Synthetic ground-truth + Precision@K, Recall@K, NDCG@K, MRR

### Results

| Metric | @5 | @10 |
|--------|-----|-----|
| Precision@K | ~0.45 | ~0.38 |
| Recall@K | ~0.25 | ~0.42 |
| NDCG@K | ~0.52 | ~0.55 |
| MRR | ~0.68 | ~0.68 |

*Representative values with synthetic data (500 employees, 80 jobs).*

### Limitations

- Synthetic data does not capture real organisational culture nuances
- TF-IDF fallback loses semantic richness vs. transformers
- Ground-truth based on skill overlap is a simplification of real relevance
- Structured score uses fixed weights (not learned)
- Does not consider detailed geographic preferences or application history

### Ethical Considerations

- **Algorithmic Bias**: Matching may perpetuate existing departmental biases
- **Transparency**: Every recommendation includes explanation (strengths + gaps)
- **Privacy**: System uses synthetic data; production requires GDPR/LGPD compliance
- **Equity**: Metrics should be monitored by subgroups (gender, seniority, department)
- **HR Autonomy**: System is a support tool, not a replacement for human decision-making

### How to Run

```bash
# Clone and install
git clone https://github.com/galafis/internal-mobility-job-matching-ai.git
cd internal-mobility-job-matching-ai
make install

# Generate synthetic data
make data

# Run API
make run-api      # http://localhost:8000/docs

# Run Dashboard
make run-ui       # http://localhost:8501

# Tests and linting
make test
make lint

# Docker
make docker-build
make docker-up    # API :8000 + Dashboard :8501
```

### Interview Talking Points

- **Hybrid matching**: "I combine semantic similarity (TF-IDF/transformers) with structured features because text alone doesn't capture level compatibility or department affinity."
- **Explainability**: "Each recommendation comes with strengths, gaps, and a summary — HR needs to understand the 'why', not just the score."
- **Gap analysis**: "I identify missing skills, classify by criticality, and suggest courses ranked by weighted relevance."
- **IR metrics**: "I use Precision@K, Recall@K, NDCG, and MRR with synthetic ground-truth to rigorously evaluate ranking quality."
- **Scalability**: "Pre-computed embeddings + vectorised scoring enable real-time matching for thousands of employees."

### Portfolio Positioning

This project demonstrates competencies in:
- **People Analytics**: Internal mobility, retention, talent development
- **NLP/IR**: Embeddings, text similarity, ranking metrics
- **ML Engineering**: Feature engineering, hybrid scoring, API serving
- **Explainable AI**: Transparent recommendations with feature breakdowns
- **Full-Stack ML**: Data → model → API → dashboard → evaluation

### HR Tech Connection

Integrates with people management platforms:
- **TOTVS RH People Analytics**: REST APIs for employee and job data ingestion from the Internal Mobility module
- **Workday**: Integration via Workday REST API for skills profiles and internal job postings
- **SAP SuccessFactors**: Career Development Planning module with algorithmic matching

---

## Project Structure

```
internal-mobility-job-matching-ai/
├── src/
│   ├── config/settings.py          # Pydantic BaseSettings
│   ├── data/generator.py           # Synthetic data generator
│   ├── matching/
│   │   ├── embeddings.py           # Text embedding engine
│   │   ├── features.py             # Structured feature scorer
│   │   ├── engine.py               # Hybrid matching engine
│   │   └── gap_analysis.py         # Skill gap analysis
│   ├── evaluation/metrics.py       # IR ranking metrics
│   ├── api/
│   │   ├── main.py                 # FastAPI application
│   │   ├── routes.py               # API endpoints
│   │   └── schemas.py              # Pydantic models
│   └── dashboard/app.py            # Streamlit UI
├── tests/                          # 80+ unit tests
├── docs/
│   ├── architecture/overview.md
│   └── examples/sample_outputs.md
├── docker/
│   ├── Dockerfile.api
│   └── Dockerfile.dashboard
├── docker-compose.yml
├── .github/workflows/ci.yml
├── Makefile
├── requirements.txt
├── requirements-dev.txt
├── .env.example
└── pyproject.toml
```

## Author

**Gabriel Demetrios Lafis** — Data Scientist & ML Engineer

## License

[MIT](LICENSE)
