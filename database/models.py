"""
Database Models and Persistence
SQLAlchemy ORM models for the Resume Screening system.
"""
import os
import json
import hashlib
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from sqlalchemy import (
    Column, Integer, String, Float, Text, DateTime, ForeignKey, create_engine
)
from sqlalchemy.orm import declarative_base, sessionmaker, relationship, Session

logger = logging.getLogger(__name__)

# ─── Database Setup ────────────────────────────────────────────────────────────
DATABASE_URL = os.environ.get(
    "DATABASE_URL",
    f"sqlite:///{Path(__file__).parent.parent}/database/resume_screening.db"
)

# Ensure directory exists
Path(DATABASE_URL.replace("sqlite:///", "")).parent.mkdir(parents=True, exist_ok=True)

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False},  # Required for SQLite with FastAPI
    echo=False,
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


# ─── ORM Models ────────────────────────────────────────────────────────────────

class Job(Base):
    __tablename__ = "jobs"

    id = Column(Integer, primary_key=True, index=True)
    job_title = Column(String(255), nullable=False)
    job_description = Column(Text, nullable=False)
    required_skills = Column(Text, default="[]")  # JSON
    preferred_skills = Column(Text, default="[]")  # JSON
    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    evaluations = relationship("Evaluation", back_populates="job", cascade="all, delete-orphan")
    candidates = relationship("Candidate", secondary="evaluations", viewonly=True)


class Candidate(Base):
    __tablename__ = "candidates"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(255))
    email = Column(String(255))
    phone = Column(String(50))
    resume_filename = Column(String(255), nullable=False)
    file_hash = Column(String(64), unique=True, index=True)  # SHA-256
    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    skills = relationship("CandidateSkill", back_populates="candidate", cascade="all, delete-orphan")
    educations = relationship("Education", back_populates="candidate", cascade="all, delete-orphan")
    experiences = relationship("Experience", back_populates="candidate", cascade="all, delete-orphan")
    evaluations = relationship("Evaluation", back_populates="candidate", cascade="all, delete-orphan")


class CandidateSkill(Base):
    __tablename__ = "candidate_skills"

    id = Column(Integer, primary_key=True, index=True)
    candidate_id = Column(Integer, ForeignKey("candidates.id"), nullable=False)
    skill = Column(String(255), nullable=False)
    category = Column(String(100))

    candidate = relationship("Candidate", back_populates="skills")


class Education(Base):
    __tablename__ = "education"

    id = Column(Integer, primary_key=True, index=True)
    candidate_id = Column(Integer, ForeignKey("candidates.id"), nullable=False)
    degree = Column(String(255))
    institution = Column(String(255))
    field = Column(String(255))
    graduation_year = Column(Integer)
    cgpa = Column(String(20))

    candidate = relationship("Candidate", back_populates="educations")


class Experience(Base):
    __tablename__ = "experience"

    id = Column(Integer, primary_key=True, index=True)
    candidate_id = Column(Integer, ForeignKey("candidates.id"), nullable=False)
    company = Column(String(255))
    job_title = Column(String(255))
    start_date = Column(String(50))
    end_date = Column(String(50))
    duration_months = Column(Integer)
    description = Column(Text)

    candidate = relationship("Candidate", back_populates="experiences")


class Evaluation(Base):
    __tablename__ = "evaluations"

    id = Column(Integer, primary_key=True, index=True)
    candidate_id = Column(Integer, ForeignKey("candidates.id"), nullable=False)
    job_id = Column(Integer, ForeignKey("jobs.id"), nullable=False)
    semantic_score = Column(Float, default=0.0)
    required_skill_score = Column(Float, default=0.0)
    preferred_skill_score = Column(Float, default=0.0)
    experience_score = Column(Float, default=0.0)
    final_score = Column(Float, default=0.0)
    rank = Column(Integer)
    matched_required_skills = Column(Text, default="[]")   # JSON
    missing_required_skills = Column(Text, default="[]")   # JSON
    matched_preferred_skills = Column(Text, default="[]")  # JSON
    missing_preferred_skills = Column(Text, default="[]")  # JSON
    summary = Column(Text)
    # JSON: projects, education, experience, interview questions and OCR
    # metadata produced by the integrated pipeline (read by the HR dashboard).
    details = Column(Text, default="{}")
    created_at = Column(DateTime, default=datetime.utcnow)

    candidate = relationship("Candidate", back_populates="evaluations")
    job = relationship("Job", back_populates="evaluations")


# ─── Database Initialization ───────────────────────────────────────────────────

def init_db():
    """Create all tables if they don't exist, and add columns introduced later."""
    Base.metadata.create_all(bind=engine)
    # create_all() never alters existing tables, so add new columns to
    # databases created by older versions of the app.
    from sqlalchemy import inspect, text
    columns = {c["name"] for c in inspect(engine).get_columns("evaluations")}
    if "details" not in columns:
        with engine.begin() as conn:
            conn.execute(text("ALTER TABLE evaluations ADD COLUMN details TEXT DEFAULT '{}'"))
        logger.info("Added evaluations.details column.")
    logger.info("Database initialized.")


def get_db() -> Session:
    """Dependency for FastAPI to get a DB session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# ─── CRUD Operations ───────────────────────────────────────────────────────────

def get_or_create_candidate(db: Session, candidate_data: Dict[str, Any]) -> Candidate:
    """
    Get existing candidate by file hash (duplicate detection) or create new.
    """
    file_hash = candidate_data.get("file_hash", "")
    existing = db.query(Candidate).filter(Candidate.file_hash == file_hash).first()
    
    if existing:
        logger.info(f"Candidate '{candidate_data.get('filename', '')}' already exists (hash match). Skipping re-insert.")
        return existing, True  # (candidate, is_duplicate)

    personal = candidate_data.get("personal_info", {})
    candidate = Candidate(
        name=personal.get("name"),
        email=personal.get("email"),
        phone=personal.get("phone"),
        resume_filename=candidate_data.get("filename", ""),
        file_hash=file_hash,
    )
    db.add(candidate)
    db.flush()  # Get ID

    # Skills
    for skill in candidate_data.get("skills", []):
        db.add(CandidateSkill(
            candidate_id=candidate.id,
            skill=skill,
            category=None,
        ))

    # Education
    for edu in candidate_data.get("education", []):
        db.add(Education(
            candidate_id=candidate.id,
            degree=edu.get("degree"),
            institution=edu.get("institution"),
            field=edu.get("field"),
            graduation_year=edu.get("graduation_year"),
            cgpa=edu.get("cgpa"),
        ))

    # Experience
    for exp in candidate_data.get("experience", []):
        db.add(Experience(
            candidate_id=candidate.id,
            company=exp.get("company"),
            job_title=exp.get("job_title"),
            start_date=exp.get("start_date"),
            end_date=exp.get("end_date"),
            duration_months=exp.get("duration_months"),
            description=exp.get("description"),
        ))

    return candidate, False


def save_job(db: Session, jd_data: Dict[str, Any]) -> Job:
    """Save a new job to the database."""
    job = Job(
        job_title=jd_data.get("job_title", "Unknown Position"),
        job_description=jd_data.get("jd_text", ""),
        required_skills=json.dumps(jd_data.get("required_skills", [])),
        preferred_skills=json.dumps(jd_data.get("preferred_skills", [])),
    )
    db.add(job)
    db.flush()
    return job


def save_evaluation(
    db: Session,
    candidate: Candidate,
    job: Job,
    candidate_data: Dict[str, Any],
) -> Evaluation:
    """Save or update evaluation for a candidate-job pair."""
    # Check if evaluation already exists
    existing = db.query(Evaluation).filter(
        Evaluation.candidate_id == candidate.id,
        Evaluation.job_id == job.id,
    ).first()

    if existing:
        # Update
        existing.semantic_score = candidate_data.get("semantic_score", 0)
        existing.required_skill_score = candidate_data.get("required_skill_score", 0)
        existing.preferred_skill_score = candidate_data.get("preferred_skill_score", 0)
        existing.experience_score = candidate_data.get("experience_score", 0)
        existing.final_score = candidate_data.get("final_score", 0)
        existing.rank = candidate_data.get("rank")
        existing.matched_required_skills = json.dumps(candidate_data.get("matched_required_skills", []))
        existing.missing_required_skills = json.dumps(candidate_data.get("missing_required_skills", []))
        existing.matched_preferred_skills = json.dumps(candidate_data.get("matched_preferred_skills", []))
        existing.missing_preferred_skills = json.dumps(candidate_data.get("missing_preferred_skills", []))
        existing.summary = candidate_data.get("ai_summary")
        return existing

    eval_record = Evaluation(
        candidate_id=candidate.id,
        job_id=job.id,
        semantic_score=candidate_data.get("semantic_score", 0),
        required_skill_score=candidate_data.get("required_skill_score", 0),
        preferred_skill_score=candidate_data.get("preferred_skill_score", 0),
        experience_score=candidate_data.get("experience_score", 0),
        final_score=candidate_data.get("final_score", 0),
        rank=candidate_data.get("rank"),
        matched_required_skills=json.dumps(candidate_data.get("matched_required_skills", [])),
        missing_required_skills=json.dumps(candidate_data.get("missing_required_skills", [])),
        matched_preferred_skills=json.dumps(candidate_data.get("matched_preferred_skills", [])),
        missing_preferred_skills=json.dumps(candidate_data.get("missing_preferred_skills", [])),
        summary=candidate_data.get("ai_summary"),
    )
    db.add(eval_record)
    return eval_record


def _final_to_internal(c: Dict[str, Any]) -> Dict[str, Any]:
    """Convert a candidate from the pipeline's final output into the flat
    field names used by get_or_create_candidate / save_evaluation.

    The final output nests scores under ``scores`` and skills under ``skills``
    and has name/email at the top level; reading it with the flat names stored
    every candidate with zero scores, no skills, no name and no summary.
    Already-flat (internal) candidates pass through unchanged.
    """
    if "scores" not in c and "final_score" in c:
        return c
    scores = c.get("scores") or {}
    skills = c.get("skills") or {}
    if isinstance(skills, list):  # internal shape: plain list of skills
        skills = {"all": skills}
    return {
        **c,
        "personal_info": c.get("personal_info") or {
            "name": c.get("name"), "email": c.get("email"), "phone": c.get("phone"),
        },
        "skills": skills.get("all", []),
        "semantic_score": scores.get("semantic", c.get("semantic_score", 0)),
        "required_skill_score": scores.get("required_skills", c.get("required_skill_score", 0)),
        "preferred_skill_score": scores.get("preferred_skills", c.get("preferred_skill_score", 0)),
        "experience_score": scores.get("experience", c.get("experience_score", 0)),
        "final_score": scores.get("final", c.get("final_score", 0)),
        "matched_required_skills": skills.get("matched_required", c.get("matched_required_skills", [])),
        "missing_required_skills": skills.get("missing_required", c.get("missing_required_skills", [])),
        "matched_preferred_skills": skills.get("matched_preferred", c.get("matched_preferred_skills", [])),
        "missing_preferred_skills": skills.get("missing_preferred", c.get("missing_preferred_skills", [])),
        "ai_summary": c.get("summary") or c.get("ai_summary"),
    }


def _details_json(c: Dict[str, Any]) -> str:
    keys = ("projects", "education", "experience", "certifications", "interview_questions",
            "input_source", "ocr", "parse_error", "phone", "linkedin", "github")
    return json.dumps({k: c.get(k) for k in keys if c.get(k) is not None}, ensure_ascii=False, default=str)


def persist_results(db: Session, pipeline_output: Dict[str, Any], job_id: Optional[int] = None) -> Dict[str, Any]:
    """
    Persist the pipeline's final output to the database.

    Args:
        db: SQLAlchemy session
        pipeline_output: final_output from core.graph (``job`` + ``candidates``)
        job_id: attach the evaluations to this existing job (e.g. the job the
            recruiter selected in the HR dashboard) instead of creating a new one

    Returns:
        dict with job_id, candidate_ids, evaluation_ids
    """
    job_out = pipeline_output.get("job") or {}
    jd_data = pipeline_output.get("processed_jd") or {
        "job_title": job_out.get("title") or "Unknown Position",
        "jd_text": job_out.get("description", ""),
        "required_skills": job_out.get("required_skills", []),
        "preferred_skills": job_out.get("preferred_skills", []),
    }
    candidates = pipeline_output.get("candidates", [])

    job = db.query(Job).filter(Job.id == job_id).first() if job_id is not None else None
    if job is None:
        job = save_job(db, jd_data)
        logger.info(f"Saved job '{job.job_title}' with ID {job.id}.")

    saved_candidates = []
    evaluation_ids = []

    for raw in candidates:
        c = _final_to_internal(raw)
        # Get or create candidate (duplicate detection via file hash)
        candidate, is_duplicate = get_or_create_candidate(db, c)
        saved_candidates.append({
            "id": candidate.id,
            "filename": c.get("filename"),
            "is_duplicate": is_duplicate,
        })

        # Save evaluation
        evaluation = save_evaluation(db, candidate, job, c)
        evaluation.details = _details_json(c)
        db.flush()
        evaluation_ids.append(evaluation.id)

    # Re-rank everything stored for this job (it may hold earlier uploads too).
    evals = db.query(Evaluation).filter(Evaluation.job_id == job.id).all()
    evals.sort(key=lambda e: (-(e.final_score or 0), -(e.required_skill_score or 0), e.id))
    for i, ev in enumerate(evals, start=1):
        ev.rank = i

    db.commit()
    logger.info(f"Persisted {len(saved_candidates)} candidates for job {job.id}.")

    return {
        "job_id": job.id,
        "saved_candidates": saved_candidates,
        "evaluation_ids": evaluation_ids,
    }


def get_jobs(db: Session) -> List[Dict]:
    """Get all jobs."""
    jobs = db.query(Job).order_by(Job.created_at.desc()).all()
    return [
        {
            "id": j.id,
            "job_title": j.job_title,
            "created_at": j.created_at.isoformat() if j.created_at else None,
        }
        for j in jobs
    ]


def _load_details(value: Optional[str]) -> Dict[str, Any]:
    try:
        data = json.loads(value or "{}")
        return data if isinstance(data, dict) else {}
    except ValueError:
        return {}


def get_job_with_candidates(db: Session, job_id: int) -> Optional[Dict]:
    """Get a job with all candidate evaluations."""
    job = db.query(Job).filter(Job.id == job_id).first()
    if not job:
        return None

    evaluations = (
        db.query(Evaluation)
        .filter(Evaluation.job_id == job_id)
        .order_by(Evaluation.rank)
        .all()
    )

    candidates_data = []
    for ev in evaluations:
        c = ev.candidate
        candidates_data.append({
            "rank": ev.rank,
            "name": c.name,
            "email": c.email,
            "filename": c.resume_filename,
            "scores": {
                "semantic": ev.semantic_score,
                "required_skills": ev.required_skill_score,
                "preferred_skills": ev.preferred_skill_score,
                "experience": ev.experience_score,
                "final": ev.final_score,
            },
            "matched_required_skills": json.loads(ev.matched_required_skills or "[]"),
            "missing_required_skills": json.loads(ev.missing_required_skills or "[]"),
            "matched_preferred_skills": json.loads(ev.matched_preferred_skills or "[]"),
            "missing_preferred_skills": json.loads(ev.missing_preferred_skills or "[]"),
            "summary": ev.summary,
            "candidate_id": c.id,
            "file_hash": c.file_hash,
            **_load_details(ev.details),
        })

    return {
        "id": job.id,
        "job_title": job.job_title,
        "job_description": job.job_description,
        "required_skills": json.loads(job.required_skills or "[]"),
        "preferred_skills": json.loads(job.preferred_skills or "[]"),
        "created_at": job.created_at.isoformat() if job.created_at else None,
        "candidates": candidates_data,
    }
