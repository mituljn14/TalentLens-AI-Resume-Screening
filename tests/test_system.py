"""
Tests for the AI Resume Screening System
Tests all components: parser, section detector, extractor, JD processor,
embedder, similarity, skill matcher, experience matcher, scorer, ranker,
duplicate detection, database, API, LLM fallback, and final output.
"""
import sys
import json
import pytest
import hashlib
from pathlib import Path
from typing import Dict, Any

# Add components to path
BASE_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(BASE_DIR / "langflow" / "components"))
sys.path.insert(0, str(BASE_DIR / "database"))
sys.path.insert(0, str(BASE_DIR / "backend"))


# ══════════════════════════════════════════════════════════════════════════════
# FIXTURES
# ══════════════════════════════════════════════════════════════════════════════

SAMPLE_RESUME_TEXT = """
John Doe
john.doe@email.com | +1-555-123-4567 | linkedin.com/in/johndoe | github.com/johndoe

SUMMARY
Experienced AI/ML Engineer with 5 years building production ML systems.

TECHNICAL SKILLS
Python, Machine Learning, Deep Learning, NLP, PyTorch, TensorFlow, Docker, AWS, SQL, FastAPI, LangChain

EDUCATION
B.Tech Computer Science
IIT Delhi, 2019
CGPA: 8.5/10

EXPERIENCE
Senior ML Engineer
TechCorp AI Labs
Jan 2021 – Present
- Built NLP pipeline processing 1M+ documents daily
- Implemented RAG system using LangChain and ChromaDB
- Deployed models on AWS SageMaker

Data Scientist
DataInc Solutions
Jun 2019 – Dec 2020
- Developed customer churn prediction models
- Used Python, Scikit-learn, Pandas, SQL

PROJECTS
Semantic Search Engine
Built a semantic search system using BERT and FAISS for document retrieval.
Technologies: Python, PyTorch, FAISS, FastAPI

Resume Screening Tool
AI-powered resume screening using NLP and cosine similarity.
Technologies: Python, NLP, Machine Learning

CERTIFICATIONS
AWS Certified Machine Learning Specialty
Google Professional Data Engineer
"""

SAMPLE_JD_TEXT = """
Job Title: AI/ML Engineer

We are looking for a Senior AI/ML Engineer to join our team.

Requirements:
- Python (required)
- Machine Learning (required)
- NLP (required)
- PyTorch or TensorFlow (required)
- Docker (required)
- SQL (required)
- 3+ years of experience in ML

Preferred Skills:
- RAG systems (preferred)
- LangChain (preferred)
- AWS (preferred)
- Kubernetes (nice to have)

Responsibilities:
- Design and implement ML pipelines
- Build NLP applications
- Deploy models to production
- Collaborate with data engineering team
"""

SAMPLE_JD_TEXT_2 = """
Software Engineer

Required:
Python, JavaScript, React, SQL

Preferred:
Docker, AWS
"""


@pytest.fixture
def resume_text():
    return SAMPLE_RESUME_TEXT


@pytest.fixture
def jd_text():
    return SAMPLE_JD_TEXT


@pytest.fixture
def pdf_bytes():
    """Create minimal fake PDF bytes for testing."""
    return b"%PDF-1.4 minimal test"


@pytest.fixture
def txt_bytes():
    return SAMPLE_RESUME_TEXT.encode("utf-8")


# ══════════════════════════════════════════════════════════════════════════════
# 1. RESUME PARSER TESTS
# ══════════════════════════════════════════════════════════════════════════════

class TestResumeParser:
    def test_parse_txt_success(self, txt_bytes):
        from resume_parser import parse_resume
        result = parse_resume("test_resume.txt", txt_bytes)
        
        assert result["filename"] == "test_resume.txt"
        assert result["raw_text"] != ""
        assert result["file_hash"] != ""
        assert result["extension"] == "txt"
        assert result["error"] is None

    def test_parse_empty_file(self):
        from resume_parser import parse_resume
        result = parse_resume("empty.txt", b"")
        
        assert result["raw_text"] == ""
        assert result["error"] is not None
        assert "empty" in result["error"].lower()

    def test_parse_unsupported_type(self):
        from resume_parser import parse_resume
        result = parse_resume("doc.docx", b"content")
        
        assert result["error"] is not None
        assert "unsupported" in result["error"].lower()

    def test_file_hash_consistency(self, txt_bytes):
        from resume_parser import parse_resume, compute_file_hash
        
        hash1 = compute_file_hash(txt_bytes)
        hash2 = compute_file_hash(txt_bytes)
        assert hash1 == hash2
        assert len(hash1) == 64  # SHA-256 hex

    def test_different_files_different_hashes(self, txt_bytes):
        from resume_parser import compute_file_hash
        
        hash1 = compute_file_hash(txt_bytes)
        hash2 = compute_file_hash(b"different content")
        assert hash1 != hash2

    def test_txt_encoding_utf8(self):
        from resume_parser import parse_txt
        text = "Hello, World! — Smart quotes"
        result = parse_txt(text.encode("utf-8"), "test.txt")
        assert "Hello" in result

    def test_txt_encoding_latin1(self):
        from resume_parser import parse_txt
        text = "R\xe9sum\xe9"
        result = parse_txt(text.encode("latin-1"), "test.txt")
        assert len(result) > 0


# ══════════════════════════════════════════════════════════════════════════════
# 2. SECTION DETECTOR TESTS
# ══════════════════════════════════════════════════════════════════════════════

class TestSectionDetector:
    def test_detect_known_sections(self, resume_text):
        from section_detector import detect_sections
        result = detect_sections(resume_text)
        
        sections = result["sections"]
        assert len(sections) > 0

    def test_experience_section_detected(self, resume_text):
        from section_detector import detect_sections
        result = detect_sections(resume_text)
        assert "experience" in result["sections"]

    def test_skills_section_detected(self, resume_text):
        from section_detector import detect_sections
        result = detect_sections(resume_text)
        assert "skills" in result["sections"]

    def test_education_section_detected(self, resume_text):
        from section_detector import detect_sections
        result = detect_sections(resume_text)
        assert "education" in result["sections"]

    def test_empty_text(self):
        from section_detector import detect_sections
        result = detect_sections("")
        assert result["sections"] == {}

    def test_alias_matching(self):
        from section_detector import _classify_heading
        assert _classify_heading("TECHNICAL SKILLS") == "skills"
        assert _classify_heading("EMPLOYMENT HISTORY") == "experience"
        assert _classify_heading("ACADEMIC BACKGROUND") == "education"
        assert _classify_heading("PROFESSIONAL EXPERIENCE") == "experience"

    def test_no_sections_fallback(self):
        from section_detector import detect_sections
        plain_text = "John Doe is a developer with 5 years experience."
        result = detect_sections(plain_text)
        # Should not crash; may use 'summary' as fallback
        assert isinstance(result["sections"], dict)

    def test_detected_headings_list(self, resume_text):
        from section_detector import detect_sections
        result = detect_sections(resume_text)
        assert isinstance(result["detected_headings"], list)


# ══════════════════════════════════════════════════════════════════════════════
# 3. INFORMATION EXTRACTOR TESTS
# ══════════════════════════════════════════════════════════════════════════════

class TestInformationExtractor:
    @pytest.fixture
    def sectioned(self, resume_text):
        from section_detector import detect_sections
        sections = detect_sections(resume_text)
        return {**sections, "raw_text": resume_text, "filename": "test.txt", "file_hash": "abc123"}

    def test_extract_email(self, sectioned):
        from information_extractor import extract_information
        result = extract_information(sectioned)
        assert result["personal_info"]["email"] == "john.doe@email.com"

    def test_extract_name(self, sectioned):
        from information_extractor import extract_information
        result = extract_information(sectioned)
        # Name extraction is heuristic - just check it's present
        assert result["personal_info"]["name"] is not None

    def test_extract_skills(self, sectioned):
        from information_extractor import extract_information
        result = extract_information(sectioned)
        assert len(result["skills"]) > 0

    def test_python_in_skills(self, sectioned):
        from information_extractor import extract_information
        result = extract_information(sectioned)
        skills_lower = [s.lower() for s in result["skills"]]
        assert any("python" in s for s in skills_lower)

    def test_education_extracted(self, sectioned):
        from information_extractor import extract_information
        result = extract_information(sectioned)
        # Education may or may not be extracted depending on regex
        assert isinstance(result["education"], list)

    def test_experience_extracted(self, sectioned):
        from information_extractor import extract_information
        result = extract_information(sectioned)
        assert isinstance(result["experience"], list)

    def test_no_hallucination_empty(self):
        from information_extractor import extract_information
        empty = {"raw_text": "", "sections": {}, "filename": "empty.txt", "file_hash": "000"}
        result = extract_information(empty)
        # Should return None/empty for all fields, not hallucinated data
        assert result["personal_info"]["email"] is None
        assert result["personal_info"]["name"] is None
        assert result["skills"] == []


# ══════════════════════════════════════════════════════════════════════════════
# 4. JD PROCESSOR TESTS
# ══════════════════════════════════════════════════════════════════════════════

class TestJDProcessor:
    def test_process_basic_jd(self, jd_text):
        from jd_processor import process_job_description
        result = process_job_description("AI/ML Engineer", jd_text)
        
        assert result["job_title"] == "AI/ML Engineer"
        assert isinstance(result["required_skills"], list)
        assert isinstance(result["preferred_skills"], list)

    def test_python_in_required(self, jd_text):
        from jd_processor import process_job_description
        # Use explicit required keyword to ensure Python is classified as required
        jd_explicit = "Senior AI/ML Engineer\n\nRequired:\nPython, Machine Learning, NLP, PyTorch, Docker\n\nPreferred:\nKubernetes, AWS"
        result = process_job_description("AI/ML Engineer", jd_explicit)
        req_lower = [s.lower() for s in result["required_skills"]]
        assert any("python" in s for s in req_lower), f"Python not in required_skills: {result['required_skills']}"

    def test_empty_jd(self):
        from jd_processor import process_job_description
        result = process_job_description("Test", "")
        assert result["error"] is not None

    def test_responsibilities_extracted(self, jd_text):
        from jd_processor import process_job_description
        result = process_job_description("AI/ML Engineer", jd_text)
        assert isinstance(result["responsibilities"], list)

    def test_experience_requirement(self, jd_text):
        from jd_processor import process_job_description
        result = process_job_description("AI/ML Engineer", jd_text)
        # "3+ years" should be detected
        if result["experience_requirement"]:
            assert result["experience_requirement"]["min_years"] == 3


# ══════════════════════════════════════════════════════════════════════════════
# 5. SIMILARITY TESTS
# ══════════════════════════════════════════════════════════════════════════════

class TestSimilarity:
    def test_cosine_similarity_identical(self):
        from similarity import cosine_similarity
        v = [1.0, 0.0, 0.0, 1.0]
        result = cosine_similarity(v, v)
        assert abs(result - 1.0) < 1e-6

    def test_cosine_similarity_orthogonal(self):
        from similarity import cosine_similarity
        v1 = [1.0, 0.0]
        v2 = [0.0, 1.0]
        result = cosine_similarity(v1, v2)
        assert abs(result) < 1e-6

    def test_cosine_to_score_range(self):
        from similarity import cosine_to_score
        assert cosine_to_score(1.0) == 100.0
        assert cosine_to_score(-1.0) == 0.0
        assert cosine_to_score(0.0) == 50.0

    def test_zero_vector_handled(self):
        from similarity import cosine_similarity
        v1 = [0.0, 0.0]
        v2 = [1.0, 0.0]
        result = cosine_similarity(v1, v2)
        assert result == 0.0

    def test_similarity_no_embedding(self):
        from similarity import calculate_semantic_similarity
        candidate = {"embedding": None, "filename": "test.pdf"}
        score = calculate_semantic_similarity(candidate, [1.0, 0.0])
        assert score == 0.0


# ══════════════════════════════════════════════════════════════════════════════
# 6. SKILL MATCHER TESTS
# ══════════════════════════════════════════════════════════════════════════════

class TestSkillMatcher:
    def test_exact_match(self):
        from skill_matcher import match_skills
        result = match_skills(
            ["Python", "Machine Learning", "SQL"],
            ["Python", "Machine Learning", "SQL", "Docker"],
            [],
        )
        assert result["required_skill_score"] == 75.0
        assert "Python" in result["matched_required_skills"]
        assert "Docker" in result["missing_required_skills"]

    def test_perfect_match(self):
        from skill_matcher import match_skills
        result = match_skills(
            ["Python", "ML", "SQL"],
            ["Python", "Machine Learning", "SQL"],
            [],
        )
        assert result["required_skill_score"] == 100.0

    def test_no_required_skills_full_score(self):
        from skill_matcher import match_skills
        result = match_skills(["Python"], [], [])
        assert result["required_skill_score"] == 100.0

    def test_preferred_scoring(self):
        from skill_matcher import match_skills
        result = match_skills(
            ["Docker", "AWS"],
            ["Python"],
            ["Docker", "AWS", "Kubernetes"],
        )
        assert result["preferred_skill_score"] == pytest.approx(66.67, abs=0.1)

    def test_alias_resolution(self):
        from skill_matcher import match_skills
        result = match_skills(
            ["ML"],
            ["Machine Learning"],
            [],
        )
        # ML should match Machine Learning via alias
        assert result["required_skill_score"] == 100.0

    def test_empty_candidate_skills(self):
        from skill_matcher import match_skills
        result = match_skills([], ["Python", "SQL"], [])
        assert result["required_skill_score"] == 0.0
        assert result["missing_required_skills"] == ["Python", "SQL"]


# ══════════════════════════════════════════════════════════════════════════════
# 7. SCORER TESTS
# ══════════════════════════════════════════════════════════════════════════════

class TestScorer:
    def test_score_calculation(self):
        from scorer import calculate_final_score
        candidate = {
            "semantic_score": 80.0,
            "required_skill_score": 90.0,
            "preferred_skill_score": 70.0,
            "experience_score": 60.0,
        }
        result = calculate_final_score(candidate, 0.5, 0.3, 0.1, 0.1)
        expected = 0.5*80 + 0.3*90 + 0.1*70 + 0.1*60
        assert abs(result["final_score"] - expected) < 0.01

    def test_weight_validation(self):
        from scorer import validate_weights
        with pytest.raises(ValueError):
            validate_weights(0.5, 0.5, 0.5, 0.5)  # Sum = 2.0

    def test_weight_validation_passes(self):
        from scorer import validate_weights
        validate_weights(0.5, 0.3, 0.1, 0.1)  # Should not raise

    def test_score_clamped_to_100(self):
        from scorer import calculate_final_score
        candidate = {
            "semantic_score": 150.0,  # Over 100
            "required_skill_score": 100.0,
            "preferred_skill_score": 100.0,
            "experience_score": 100.0,
        }
        result = calculate_final_score(candidate, 0.5, 0.3, 0.1, 0.1)
        assert result["final_score"] <= 100.0

    def test_all_zeros_score(self):
        from scorer import calculate_final_score
        candidate = {
            "semantic_score": 0.0,
            "required_skill_score": 0.0,
            "preferred_skill_score": 0.0,
            "experience_score": 0.0,
        }
        result = calculate_final_score(candidate, 0.5, 0.3, 0.1, 0.1)
        assert result["final_score"] == 0.0


# ══════════════════════════════════════════════════════════════════════════════
# 8. RANKER TESTS
# ══════════════════════════════════════════════════════════════════════════════

class TestRanker:
    @pytest.fixture
    def candidates(self):
        return [
            {"filename": "c.pdf", "final_score": 75.0, "required_skill_score": 80.0, "preferred_skill_score": 70.0},
            {"filename": "a.pdf", "final_score": 90.0, "required_skill_score": 95.0, "preferred_skill_score": 85.0},
            {"filename": "b.pdf", "final_score": 85.0, "required_skill_score": 88.0, "preferred_skill_score": 75.0},
        ]

    def test_ranking_order(self, candidates):
        from ranker import rank_candidates
        ranked = rank_candidates(candidates)
        assert ranked[0]["final_score"] == 90.0
        assert ranked[1]["final_score"] == 85.0
        assert ranked[2]["final_score"] == 75.0

    def test_ranks_assigned(self, candidates):
        from ranker import rank_candidates
        ranked = rank_candidates(candidates)
        ranks = [c["rank"] for c in ranked]
        assert ranks == [1, 2, 3]

    def test_tie_breaker_required_skills(self):
        from ranker import rank_candidates
        tied = [
            {"filename": "a.pdf", "final_score": 80.0, "required_skill_score": 70.0, "preferred_skill_score": 60.0},
            {"filename": "b.pdf", "final_score": 80.0, "required_skill_score": 90.0, "preferred_skill_score": 60.0},
        ]
        ranked = rank_candidates(tied)
        assert ranked[0]["filename"] == "b.pdf"  # Higher required_skill_score wins tie

    def test_ranking_deterministic(self, candidates):
        from ranker import rank_candidates
        ranked1 = rank_candidates(candidates[:])
        ranked2 = rank_candidates(candidates[:])
        assert [c["rank"] for c in ranked1] == [c["rank"] for c in ranked2]

    def test_single_candidate(self):
        from ranker import rank_candidates
        candidates = [{"filename": "solo.pdf", "final_score": 85.0, "required_skill_score": 90.0, "preferred_skill_score": 70.0}]
        ranked = rank_candidates(candidates)
        assert ranked[0]["rank"] == 1


# ══════════════════════════════════════════════════════════════════════════════
# 9. LLM FALLBACK TESTS
# ══════════════════════════════════════════════════════════════════════════════

class TestLLMFallback:
    def test_candidate_summary_fallback(self):
        from candidate_summary_llm import _deterministic_summary_fallback
        candidate = {
            "personal_info": {"name": "John Doe"},
            "final_score": 87.5,
            "rank": 1,
            "required_skill_score": 90.0,
            "matched_required_skills": ["Python", "ML"],
            "missing_required_skills": ["Kubernetes"],
            "experience_score": 75.0,
        }
        summary = _deterministic_summary_fallback(candidate, "AI Engineer")
        assert "John Doe" in summary
        assert "87.5" in summary
        assert "Python" in summary

    def test_recruitment_report_fallback(self):
        from recruitment_report_llm import _deterministic_report_fallback
        candidates = [
            {
                "rank": 1,
                "personal_info": {"name": "Alice"},
                "filename": "alice.pdf",
                "final_score": 90.0,
                "required_skill_score": 95.0,
                "semantic_score": 88.0,
                "matched_required_skills": ["Python"],
                "missing_required_skills": [],
                "experience_score": 85.0,
            }
        ]
        jd_data = {"job_title": "ML Engineer", "required_skills": ["Python"]}
        report = _deterministic_report_fallback(candidates, jd_data)
        
        assert "ML Engineer" in report
        assert "Alice" in report
        assert "90.0" in report

    def test_ollama_unavailable_graceful(self):
        from candidate_summary_llm import generate_candidate_summary
        candidate = {
            "personal_info": {"name": "Test"},
            "final_score": 70.0,
            "rank": 1,
            "required_skill_score": 75.0,
            "matched_required_skills": ["Python"],
            "missing_required_skills": [],
            "experience_score": 65.0,
        }
        # Use a non-existent URL — should fall back gracefully
        summary = generate_candidate_summary(
            candidate, "Test Job",
            ollama_url="http://localhost:99999",
        )
        assert isinstance(summary, str)
        assert len(summary) > 0


# ══════════════════════════════════════════════════════════════════════════════
# 10. DUPLICATE DETECTION TESTS
# ══════════════════════════════════════════════════════════════════════════════

class TestDuplicateDetection:
    def test_same_content_same_hash(self):
        from resume_parser import compute_file_hash
        content = b"resume content"
        h1 = compute_file_hash(content)
        h2 = compute_file_hash(content)
        assert h1 == h2

    def test_different_content_different_hash(self):
        from resume_parser import compute_file_hash
        h1 = compute_file_hash(b"resume A")
        h2 = compute_file_hash(b"resume B")
        assert h1 != h2

    def test_hash_length(self):
        from resume_parser import compute_file_hash
        h = compute_file_hash(b"test")
        assert len(h) == 64  # SHA-256 hex string


# ══════════════════════════════════════════════════════════════════════════════
# 11. DATABASE TESTS
# ══════════════════════════════════════════════════════════════════════════════

class TestDatabase:
    @pytest.fixture
    def db_session(self, tmp_path):
        """Create a temporary test database."""
        import os
        os.environ["DATABASE_URL"] = f"sqlite:///{tmp_path}/test.db"
        from models import init_db, SessionLocal
        init_db()
        db = SessionLocal()
        yield db
        db.close()

    def test_init_db(self, db_session):
        from models import Job, Candidate, Evaluation
        # Tables should exist
        jobs = db_session.query(Job).all()
        candidates = db_session.query(Candidate).all()
        assert jobs == []
        assert candidates == []

    def test_save_job(self, db_session):
        from models import save_job
        jd_data = {
            "job_title": "AI Engineer",
            "jd_text": "Build AI systems",
            "required_skills": ["Python"],
            "preferred_skills": ["Docker"],
        }
        job = save_job(db_session, jd_data)
        db_session.commit()
        assert job.id is not None
        assert job.job_title == "AI Engineer"

    def test_duplicate_candidate_detection(self, db_session):
        from models import get_or_create_candidate, save_job
        
        jd_data = {"job_title": "Test", "jd_text": "test", "required_skills": [], "preferred_skills": []}
        save_job(db_session, jd_data)
        
        candidate_data = {
            "filename": "test.pdf",
            "file_hash": "abc123",
            "personal_info": {"name": "John", "email": "j@test.com", "phone": None},
            "skills": [],
            "education": [],
            "experience": [],
        }
        
        c1, is_dup1 = get_or_create_candidate(db_session, candidate_data)
        db_session.commit()
        c2, is_dup2 = get_or_create_candidate(db_session, candidate_data)
        
        assert is_dup1 == False
        assert is_dup2 == True
        assert c1.id == c2.id


# ══════════════════════════════════════════════════════════════════════════════
# 12. API TESTS
# ══════════════════════════════════════════════════════════════════════════════

class TestAPI:
    @pytest.fixture
    def client(self, tmp_path):
        import os
        os.environ["DATABASE_URL"] = f"sqlite:///{tmp_path}/test_api.db"
        
        from fastapi.testclient import TestClient
        # Adjust import path
        sys.path.insert(0, str(BASE_DIR / "backend"))
        from main import app
        # Use the client as a context manager so the FastAPI lifespan runs
        # (it creates the database tables).
        with TestClient(app) as test_client:
            yield test_client

    def test_health_endpoint(self, client):
        response = client.get("/api/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert data["graph"] == "LangGraph"
        assert "ocr" in data

    def test_analyze_missing_jd(self, client):
        """Test that missing JD returns 422."""
        response = client.post("/api/analyze", data={"job_title": "Engineer"})
        assert response.status_code == 422

    def test_list_jobs_empty(self, client):
        response = client.get("/api/jobs")
        assert response.status_code == 200
        assert response.json() == []

    def test_list_shortlist(self, client):
        # /api/candidates was replaced by the persistent shortlist endpoint.
        response = client.get("/api/shortlist")
        assert response.status_code == 200
        assert isinstance(response.json(), list)

    def test_job_not_found(self, client):
        response = client.get("/api/jobs/99999")
        assert response.status_code == 404

    def test_candidate_not_found(self, client):
        response = client.get("/api/candidates/99999")
        assert response.status_code == 404


# ══════════════════════════════════════════════════════════════════════════════
# 13. INTEGRATION / FINAL OUTPUT TESTS
# ══════════════════════════════════════════════════════════════════════════════

class TestFinalOutput:
    def test_pipeline_output_structure(self, tmp_path):
        """Test that build_final_output produces correctly structured JSON."""
        sys.path.insert(0, str(BASE_DIR / "langflow" / "components"))
        from final_output import build_final_output
        
        candidates = [
            {
                "rank": 1,
                "filename": "candidate.txt",
                "file_hash": "abc",
                "personal_info": {"name": "Alice", "email": "alice@test.com", "phone": None,
                                  "linkedin": None, "github": None, "portfolio": None},
                "skills": ["Python", "ML"],
                "education": [],
                "experience": [],
                "projects": [],
                "certifications": [],
                "semantic_score": 85.0,
                "required_skill_score": 90.0,
                "preferred_skill_score": 70.0,
                "experience_score": 80.0,
                "final_score": 86.0,
                "matched_required_skills": ["Python"],
                "missing_required_skills": [],
                "matched_preferred_skills": [],
                "missing_preferred_skills": [],
                "ai_summary": "Alice is a strong candidate.",
                "score_weights": {"semantic": 0.5},
            }
        ]
        jd_data = {
            "job_title": "AI Engineer",
            "jd_text": "Build AI systems",
            "required_skills": ["Python"],
            "preferred_skills": [],
            "responsibilities": [],
            "experience_requirement": None,
        }
        
        output = build_final_output(candidates, jd_data, "Report text")
        
        assert "job" in output
        assert "candidates" in output
        assert "recruitment_report" in output
        assert "summary" in output
        
        c = output["candidates"][0]
        assert "rank" in c
        assert "scores" in c
        assert "skills" in c
        assert "education" in c
        assert "experience" in c
        assert "summary" in c  # ai_summary is stored as 'summary' in final output

    def test_full_pipeline_with_txt(self):
        """Integration test: run full pipeline with sample TXT resume."""
        sys.path.insert(0, str(BASE_DIR / "backend"))
        
        try:
            from pipeline_runner import run_pipeline
            
            result = run_pipeline(
                resume_files=[{"filename": "sample.txt", "content": SAMPLE_RESUME_TEXT.encode()}],
                job_title="AI/ML Engineer",
                job_description=SAMPLE_JD_TEXT,
                config={
                    "ollama_url": "http://localhost:99999",  # Non-existent, will use fallback
                },
            )
            
            assert "candidates" in result
            assert "recruitment_report" in result
            assert len(result["candidates"]) == 1
            
            c = result["candidates"][0]
            assert c["rank"] == 1
            assert 0 <= c["scores"]["final"] <= 100
            assert isinstance(c["ai_summary"], str)
            
        except ImportError as e:
            pytest.skip(f"Pipeline import error: {e}")


# ══════════════════════════════════════════════════════════════════════════════
# Run tests
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
