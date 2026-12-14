"""
Mock data for the HR Dashboard & Interview Prep Assistant.

This module provides realistic sample data that mirrors the expected FastAPI backend
schema. It allows the Streamlit UI to run immediately with USE_MOCK_DATA=True in
api_client.py.

Schema notes (contract for backend teammates):
- Job: {job_id, title, department, location, experience_level, required_skills[],
        description, status, created_at}
- Candidate: {candidate_id, job_id, name, email, location, years_experience,
              education, education_details, rank, overall_score,
              section_scores{skills,experience,education}, matched_skills[],
              missing_skills[], projects[], resume_summary, duplicate_flag,
              duplicate_of, upskilling_recommendations[]}
- Bias report: {job_id, generated_at, fairness_score, summary, methodology,
                rows[{candidate_id,name,original_rank,masked_rank,rank_shift,
                      overall_score,notes}]}
"""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime
from typing import Any

JOBS: list[dict[str, Any]] = [
    {
        "job_id": "JOB-1001",
        "title": "AI Engineer",
        "department": "Product Engineering",
        "location": "Bengaluru, India (Hybrid)",
        "experience_level": "2-5 years",
        "required_skills": [
            "Python",
            "Machine Learning",
            "LLMs",
            "LangChain",
            "SQL",
            "AWS",
            "Docker",
            "Communication",
        ],
        "description": (
            "We are seeking an AI Engineer to design, build, and deploy LLM-powered "
            "applications. Responsibilities include building RAG pipelines, integrating "
            "vector databases, developing APIs, evaluating model quality, and collaborating "
            "with product teams. Required: Python, ML fundamentals, prompt engineering/LLMs, "
            "SQL, and cloud deployment experience. Nice to have: LangChain, AWS, Docker, MLOps."
        ),
        "status": "Active",
        "created_at": "2026-11-20",
    },
    {
        "job_id": "JOB-1002",
        "title": "Full Stack Developer",
        "department": "Platform",
        "location": "Remote (India)",
        "experience_level": "1-4 years",
        "required_skills": [
            "React",
            "Node.js",
            "TypeScript",
            "PostgreSQL",
            "REST APIs",
            "Docker",
            "Git",
        ],
        "description": (
            "Looking for a Full Stack Developer to build scalable web applications. "
            "You will develop React frontends, Node.js APIs, design PostgreSQL schemas, "
            "write tests, and deploy services using Docker/CI pipelines."
        ),
        "status": "Active",
        "created_at": "2026-11-25",
    },
    {
        "job_id": "JOB-1003",
        "title": "Data Analyst",
        "department": "Business Intelligence",
        "location": "Mumbai, India",
        "experience_level": "0-2 years",
        "required_skills": ["SQL", "Python", "Excel", "Power BI", "Statistics", "Communication"],
        "description": (
            "Entry-level Data Analyst role focused on SQL reporting, dashboarding, "
            "and business insights. Requires strong SQL, Excel, and communication skills."
        ),
        "status": "Active",
        "created_at": "2026-12-01",
    },
]


CANDIDATES_BY_JOB: dict[str, list[dict[str, Any]]] = {
    "JOB-1001": [
        {
            "candidate_id": "CAND-1001",
            "job_id": "JOB-1001",
            "name": "Aarav Mehta",
            "email": "aarav.mehta@example.com",
            "location": "Pune, India",
            "years_experience": 4.5,
            "education": "B.Tech Computer Science",
            "education_details": "B.Tech in Computer Science, VIT Pune (2021)",
            "rank": 1,
            "overall_score": 92,
            "section_scores": {"skills": 95, "experience": 90, "education": 88},
            "matched_skills": ["Python", "Machine Learning", "LLMs", "LangChain", "SQL", "AWS", "Docker"],
            "missing_skills": ["Communication"],
            "projects": [
                "Built a RAG-based HR policy assistant using LangChain, OpenAI, and Pinecone; reduced query time by 40%.",
                "Deployed an ML inference API on AWS ECS with Docker and CI/CD.",
                "Created SQL-based evaluation dashboards for LLM response quality."
            ],
            "resume_summary": "AI engineer with strong LLM/RAG delivery experience and production deployment on AWS.",
            "duplicate_flag": False,
            "duplicate_of": None,
            "upskilling_recommendations": [
                "Prepare stakeholder-facing communication examples (project demos, incident updates)."
            ],
        },
        {
            "candidate_id": "CAND-1002",
            "job_id": "JOB-1001",
            "name": "Sneha Iyer",
            "email": "sneha.iyer@example.com",
            "location": "Bengaluru, India",
            "years_experience": 3.0,
            "education": "M.S. Data Science",
            "education_details": "M.S. Data Science, IIIT Bangalore (2023)",
            "rank": 2,
            "overall_score": 88,
            "section_scores": {"skills": 90, "experience": 82, "education": 93},
            "matched_skills": ["Python", "Machine Learning", "LLMs", "SQL", "Communication"],
            "missing_skills": ["LangChain", "AWS", "Docker"],
            "projects": [
                "Fine-tuned a domain Q&A model and evaluated hallucination rates using prompt test suites.",
                "Built NLP pipeline for resume skill extraction with Python and spaCy.",
                "Presented model risk findings to product and business stakeholders."
            ],
            "resume_summary": "Data scientist transitioning into applied AI engineering with strong ML/NLP fundamentals.",
            "duplicate_flag": False,
            "duplicate_of": None,
            "upskilling_recommendations": [
                "Build a LangChain RAG prototype with vector DB retrieval.",
                "Deploy a containerized model API on AWS (ECS/Lambda)."
            ],
        },
        {
            "candidate_id": "CAND-1003",
            "job_id": "JOB-1001",
            "name": "Rohan Kulkarni",
            "email": "rohan.kulkarni@example.com",
            "location": "Hyderabad, India",
            "years_experience": 5.0,
            "education": "B.E. Information Technology",
            "education_details": "B.E. IT, Pune University (2019)",
            "rank": 3,
            "overall_score": 81,
            "section_scores": {"skills": 78, "experience": 88, "education": 75},
            "matched_skills": ["Python", "SQL", "AWS", "Docker", "Machine Learning"],
            "missing_skills": ["LLMs", "LangChain", "Communication"],
            "projects": [
                "Developed churn prediction models and scheduled retraining jobs.",
                "Containerized Python services with Docker and deployed to AWS.",
                "Optimized SQL ETL jobs reducing runtime by 30%."
            ],
            "resume_summary": "ML/platform engineer with strong backend and cloud skills; limited hands-on LLM app work.",
            "duplicate_flag": False,
            "duplicate_of": None,
            "upskilling_recommendations": [
                "Complete an LLM application project (prompting, evaluation, RAG).",
                "Practice explaining technical trade-offs to non-technical stakeholders."
            ],
        },
        {
            "candidate_id": "CAND-1004",
            "job_id": "JOB-1001",
            "name": "Priya Nair",
            "email": "priya.nair@example.com",
            "location": "Kochi, India",
            "years_experience": 2.5,
            "education": "B.Tech Artificial Intelligence",
            "education_details": "B.Tech AI, CUSAT (2023)",
            "rank": 4,
            "overall_score": 76,
            "section_scores": {"skills": 80, "experience": 68, "education": 84},
            "matched_skills": ["Python", "Machine Learning", "LLMs", "LangChain"],
            "missing_skills": ["SQL", "AWS", "Docker", "Communication"],
            "projects": [
                "Built a document Q&A chatbot using LangChain and FAISS.",
                "Implemented prompt templates for interview question generation.",
                "Created a Streamlit demo for resume-to-JD matching."
            ],
            "resume_summary": "Early-career AI developer with good LLM project exposure but limited production/cloud experience.",
            "duplicate_flag": False,
            "duplicate_of": None,
            "upskilling_recommendations": [
                "Learn SQL for data extraction and feature analysis.",
                "Gain hands-on AWS + Docker deployment experience."
            ],
        },
        {
            "candidate_id": "CAND-1005",
            "job_id": "JOB-1001",
            "name": "Aditya Sharma",
            "email": "aditya.sharma@example.com",
            "location": "Delhi, India",
            "years_experience": 6.0,
            "education": "MCA",
            "education_details": "MCA, Delhi University (2018)",
            "rank": 5,
            "overall_score": 72,
            "section_scores": {"skills": 65, "experience": 85, "education": 70},
            "matched_skills": ["Python", "SQL", "AWS", "Communication"],
            "missing_skills": ["Machine Learning", "LLMs", "LangChain", "Docker"],
            "projects": [
                "Led migration of legacy Python services to AWS.",
                "Built SQL reporting pipelines for operations analytics.",
                "Coordinated cross-team delivery and client status communication."
            ],
            "resume_summary": "Experienced software/cloud engineer with strong delivery record but skill gap in modern LLM tooling.",
            "duplicate_flag": False,
            "duplicate_of": None,
            "upskilling_recommendations": [
                "Take practical ML/LLM fundamentals course and build a capstone project.",
                "Learn Docker and LangChain for AI application deployment."
            ],
        },
        {
            "candidate_id": "CAND-1006",
            "job_id": "JOB-1001",
            "name": "Neha Verma",
            "email": "neha.verma@example.com",
            "location": "Noida, India",
            "years_experience": 1.5,
            "education": "B.Sc Computer Science",
            "education_details": "B.Sc Computer Science, Delhi University (2024)",
            "rank": 6,
            "overall_score": 64,
            "section_scores": {"skills": 62, "experience": 55, "education": 78},
            "matched_skills": ["Python", "SQL", "Communication"],
            "missing_skills": ["Machine Learning", "LLMs", "LangChain", "AWS", "Docker"],
            "projects": [
                "Created a Python script to clean and classify resume data.",
                "Built basic SQL dashboards for hiring funnel metrics.",
                "Documented project requirements and presented demos to faculty."
            ],
            "resume_summary": "Junior candidate with coding basics and communication skills; needs applied AI/ML experience.",
            "duplicate_flag": False,
            "duplicate_of": None,
            "upskilling_recommendations": [
                "Build an end-to-end ML project with model evaluation.",
                "Learn LLM APIs and cloud deployment fundamentals."
            ],
        },
        {
            "candidate_id": "CAND-1007",
            "job_id": "JOB-1001",
            "name": "Aarav Mehta",
            "email": "aarav.m.resume@example.com",
            "location": "Pune, India",
            "years_experience": 4.5,
            "education": "B.Tech Computer Science",
            "education_details": "B.Tech in Computer Science, VIT Pune (2021)",
            "rank": 7,
            "overall_score": 91,
            "section_scores": {"skills": 94, "experience": 90, "education": 88},
            "matched_skills": ["Python", "Machine Learning", "LLMs", "LangChain", "SQL", "AWS", "Docker"],
            "missing_skills": ["Communication"],
            "projects": [
                "RAG assistant for HR policy documents using LangChain and Pinecone.",
                "Deployed inference API on AWS ECS with Docker."
            ],
            "resume_summary": "Likely duplicate submission of CAND-1001 with minor resume differences.",
            "duplicate_flag": True,
            "duplicate_of": "CAND-1001",
            "upskilling_recommendations": [
                "Prepare stakeholder-facing communication examples (project demos, incident updates)."
            ],
        },
        {
            "candidate_id": "CAND-1008",
            "job_id": "JOB-1001",
            "name": "Karan Patel",
            "email": "karan.patel@example.com",
            "location": "Ahmedabad, India",
            "years_experience": 0.8,
            "education": "B.E. Computer Engineering",
            "education_details": "B.E. Computer Engineering, GTU (2025)",
            "rank": 8,
            "overall_score": 49,
            "section_scores": {"skills": 45, "experience": 35, "education": 72},
            "matched_skills": ["Python"],
            "missing_skills": ["Machine Learning", "LLMs", "LangChain", "SQL", "AWS", "Docker", "Communication"],
            "projects": [
                "Academic mini-project: sentiment analysis using basic Python scripts.",
                "Built a static portfolio website."
            ],
            "resume_summary": "Entry-level candidate with limited alignment to AI Engineer requirements.",
            "duplicate_flag": False,
            "duplicate_of": None,
            "upskilling_recommendations": [
                "Learn ML fundamentals, SQL, and LLM app development.",
                "Build deployed projects demonstrating end-to-end AI engineering skills."
            ],
        },
    ],
    "JOB-1002": [
        {
            "candidate_id": "CAND-2001",
            "job_id": "JOB-1002",
            "name": "Meera Joshi",
            "email": "meera.joshi@example.com",
            "location": "Mumbai, India",
            "years_experience": 3.5,
            "education": "B.Tech IT",
            "education_details": "B.Tech IT, KJ Somaiya (2022)",
            "rank": 1,
            "overall_score": 90,
            "section_scores": {"skills": 92, "experience": 88, "education": 86},
            "matched_skills": ["React", "Node.js", "TypeScript", "PostgreSQL", "REST APIs", "Docker", "Git"],
            "missing_skills": [],
            "projects": [
                "Built a multi-tenant React dashboard with Node.js APIs and PostgreSQL.",
                "Implemented CI/CD and Dockerized deployments."
            ],
            "resume_summary": "Strong full-stack profile with excellent role alignment.",
            "duplicate_flag": False,
            "duplicate_of": None,
            "upskilling_recommendations": ["Continue deepening system design skills."],
        },
        {
            "candidate_id": "CAND-2002",
            "job_id": "JOB-1002",
            "name": "Siddharth Rao",
            "email": "siddharth.rao@example.com",
            "location": "Chennai, India",
            "years_experience": 2.0,
            "education": "B.E. CSE",
            "education_details": "B.E. CSE, Anna University (2023)",
            "rank": 2,
            "overall_score": 74,
            "section_scores": {"skills": 76, "experience": 68, "education": 80},
            "matched_skills": ["React", "Node.js", "Git", "REST APIs"],
            "missing_skills": ["TypeScript", "PostgreSQL", "Docker"],
            "projects": [
                "Developed a React/Node.js job portal with REST APIs.",
                "Built authentication and admin dashboard features."
            ],
            "resume_summary": "Good web fundamentals with some backend/devops gaps.",
            "duplicate_flag": False,
            "duplicate_of": None,
            "upskilling_recommendations": ["Add TypeScript and PostgreSQL production experience."],
        },
        {
            "candidate_id": "CAND-2003",
            "job_id": "JOB-1002",
            "name": "Ishita Banerjee",
            "email": "ishita.banerjee@example.com",
            "location": "Kolkata, India",
            "years_experience": 1.2,
            "education": "B.Sc Computer Science",
            "education_details": "B.Sc CS, Jadavpur University (2024)",
            "rank": 3,
            "overall_score": 63,
            "section_scores": {"skills": 60, "experience": 55, "education": 78},
            "matched_skills": ["React", "Git"],
            "missing_skills": ["Node.js", "TypeScript", "PostgreSQL", "REST APIs", "Docker"],
            "projects": ["Built a React portfolio and small CRUD UI."],
            "resume_summary": "Frontend-leaning junior candidate; needs backend and deployment skills.",
            "duplicate_flag": False,
            "duplicate_of": None,
            "upskilling_recommendations": ["Learn Node.js/TypeScript and SQL-backed APIs."],
        },
    ],
    "JOB-1003": [],
}


BIAS_REPORT_BY_JOB: dict[str, dict[str, Any]] = {
    "JOB-1001": {
        "job_id": "JOB-1001",
        "generated_at": "2026-12-06 09:00:00",
        "fairness_score": 96.0,
        "methodology": (
            "Identity-masked re-ranking hides candidate name, gendered pronouns, college, "
            "location, and email domain before scoring/ranking. Rank shift compares original "
            "rank vs masked rank."
        ),
        "summary": (
            "Minimal rank movement observed after masking identity attributes. "
            "No systematic bias signal detected in this mock run; one borderline candidate moved up by 1."
        ),
        "rows": [
            {"candidate_id": "CAND-1001", "name": "Aarav Mehta", "original_rank": 1, "masked_rank": 1, "rank_shift": 0, "overall_score": 92, "notes": "No change."},
            {"candidate_id": "CAND-1002", "name": "Sneha Iyer", "original_rank": 2, "masked_rank": 2, "rank_shift": 0, "overall_score": 88, "notes": "No change."},
            {"candidate_id": "CAND-1003", "name": "Rohan Kulkarni", "original_rank": 3, "masked_rank": 4, "rank_shift": -1, "overall_score": 81, "notes": "Slight drop after masking; within tolerance."},
            {"candidate_id": "CAND-1004", "name": "Priya Nair", "original_rank": 4, "masked_rank": 3, "rank_shift": 1, "overall_score": 76, "notes": "Moved up after masking; review recommended."},
            {"candidate_id": "CAND-1005", "name": "Aditya Sharma", "original_rank": 5, "masked_rank": 5, "rank_shift": 0, "overall_score": 72, "notes": "No change."},
            {"candidate_id": "CAND-1006", "name": "Neha Verma", "original_rank": 6, "masked_rank": 6, "rank_shift": 0, "overall_score": 64, "notes": "No change."},
            {"candidate_id": "CAND-1007", "name": "Aarav Mehta (Duplicate)", "original_rank": 7, "masked_rank": 7, "rank_shift": 0, "overall_score": 91, "notes": "Duplicate record retained for audit."},
            {"candidate_id": "CAND-1008", "name": "Karan Patel", "original_rank": 8, "masked_rank": 8, "rank_shift": 0, "overall_score": 49, "notes": "No change."},
        ],
    },
    "JOB-1002": {
        "job_id": "JOB-1002",
        "generated_at": "2026-12-06 09:00:00",
        "fairness_score": 100.0,
        "methodology": "Identity-masked re-ranking with name/college/location removed.",
        "summary": "No rank changes after identity masking.",
        "rows": [
            {"candidate_id": "CAND-2001", "name": "Meera Joshi", "original_rank": 1, "masked_rank": 1, "rank_shift": 0, "overall_score": 90, "notes": "No change."},
            {"candidate_id": "CAND-2002", "name": "Siddharth Rao", "original_rank": 2, "masked_rank": 2, "rank_shift": 0, "overall_score": 74, "notes": "No change."},
            {"candidate_id": "CAND-2003", "name": "Ishita Banerjee", "original_rank": 3, "masked_rank": 3, "rank_shift": 0, "overall_score": 63, "notes": "No change."},
        ],
    },
    "JOB-1003": {
        "job_id": "JOB-1003",
        "generated_at": "2026-12-06 09:00:00",
        "fairness_score": 100.0,
        "methodology": "Identity-masked re-ranking (mock).",
        "summary": "No candidates available for bias evaluation yet.",
        "rows": [],
    },
}


def get_jobs() -> list[dict[str, Any]]:
    """Return a deep copy of mock jobs."""
    return deepcopy(JOBS)


def get_job_by_id(job_id: str) -> dict[str, Any] | None:
    """Return a single job by id."""
    for job in JOBS:
        if job["job_id"] == job_id:
            return deepcopy(job)
    return None


def get_candidates(job_id: str) -> list[dict[str, Any]]:
    """Return a deep copy of candidates for a job, sorted by rank."""
    candidates = deepcopy(CANDIDATES_BY_JOB.get(job_id, []))
    return sorted(candidates, key=lambda c: c.get("rank", 999))


def get_bias_report(job_id: str) -> dict[str, Any]:
    """Return a deep copy of the bias report for a job."""
    report = deepcopy(BIAS_REPORT_BY_JOB.get(job_id))
    if report:
        return report
    return {
        "job_id": job_id,
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "fairness_score": 100.0,
        "methodology": "Identity-masked re-ranking (mock).",
        "summary": "No bias report available for this job yet.",
        "rows": [],
    }


def add_job(job: dict[str, Any]) -> dict[str, Any]:
    """Add a job to mock store (used by mock API client)."""
    JOBS.insert(0, job)
    CANDIDATES_BY_JOB.setdefault(job["job_id"], [])
    BIAS_REPORT_BY_JOB.setdefault(job["job_id"], {
        "job_id": job["job_id"],
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "fairness_score": 100.0,
        "methodology": "Identity-masked re-ranking (mock).",
        "summary": "No candidates available for bias evaluation yet.",
        "rows": [],
    })
    return deepcopy(job)
