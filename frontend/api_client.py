
"""
API client wrapper for the HR Dashboard & Interview Prep Assistant.

Supports three data source modes:
- mock:        built-in mock_data.py
- kaggle:      local Kaggle dataset (Resume.csv / local PDFs) via dataset_loader.py
- team:        Live Team Backend/DB (direct DB functions; FastAPI fallback)

Expected backend endpoints (fastapi fallback):
- GET  /jobs
- POST /jobs
- POST /upload-resumes?job_id=...
- GET  /candidates/{job_id}
- POST /generate-questions
- GET  /bias-report/{job_id}
"""

from __future__ import annotations

import os
import sys
import time
from typing import Any, Callable

import requests

# Ensure repo root is importable when running from frontend/.
_HERE = os.path.dirname(__file__)
_REPO_ROOT = os.path.abspath(os.path.join(_HERE, ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

# Read the repo's .env before DATA_SOURCE_MODE / API_BASE_URL below are evaluated.
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(_REPO_ROOT, ".env"))
except ImportError:
    pass

import dataset_loader
import mock_data

# Modes: "mock", "kaggle", "team" (Live Team Backend/DB), "fastapi" (legacy alias)
DATA_SOURCE_MODE: str = os.getenv("DATA_SOURCE_MODE", "mock").strip().lower()
API_BASE_URL: str = os.getenv("API_BASE_URL", "http://localhost:8000")
API_TIMEOUT_SECONDS: int = int(os.getenv("API_TIMEOUT_SECONDS", "30"))

# Backward-compat flag
USE_MOCK_DATA: bool = DATA_SOURCE_MODE == "mock"

# In-memory store for kaggle/loaded candidates per job.
_KAGGLE_CANDIDATES_BY_JOB: dict[str, list[dict[str, Any]]] = {}
_KAGGLE_JOBS: list[dict[str, Any]] = []
_KAGGLE_JOBS_SEEDED = False


class APIClientError(RuntimeError):
    """Raised when the API client cannot fulfill a request."""


def re_split_name(base: str) -> list[str]:
    import re as _re
    parts = [p for p in _re.split(r"[^A-Za-z]+", base) if len(p) > 1]
    drop = {"resume", "cv", "pdf", "docx", "final", "updated", "copy"}
    return [p.capitalize() for p in parts if p.lower() not in drop][:3]


def _url(path: str) -> str:
    return f"{API_BASE_URL.rstrip('/')}/{path.lstrip('/')}"


def _request(method: str, path: str, **kwargs: Any) -> Any:
    """Perform an HTTP request and return parsed JSON."""
    try:
        response = requests.request(method, _url(path), timeout=API_TIMEOUT_SECONDS, **kwargs)
        response.raise_for_status()
        if response.content:
            return response.json()
        return None
    except requests.RequestException as exc:
        raise APIClientError(f"API request failed ({method} {path}): {exc}") from exc
    except ValueError as exc:
        raise APIClientError(f"API returned invalid JSON ({method} {path}): {exc}") from exc


def set_data_source_mode(mode: str) -> None:
    """Set module data source mode at runtime (used by Streamlit sidebar)."""
    global DATA_SOURCE_MODE, USE_MOCK_DATA
    mode = (mode or "mock").strip().lower()
    if mode not in {"mock", "kaggle", "team", "fastapi"}:
        mode = "mock"
    DATA_SOURCE_MODE = mode
    USE_MOCK_DATA = mode == "mock"


def get_data_source_mode() -> str:
    return DATA_SOURCE_MODE


def _ensure_kaggle_seed() -> None:
    """Seed a default job for Kaggle mode so the UI is usable immediately."""
    global _KAGGLE_JOBS_SEEDED
    if _KAGGLE_JOBS_SEEDED:
        return
    if not _KAGGLE_JOBS:
        _KAGGLE_JOBS.append(
            {
                "job_id": "JOB-KAGGLE-001",
                "title": "Junior AI / ML Engineer",
                "department": "AI & Data Science",
                "location": "Bengaluru, India",
                "experience_level": "0-1 years",
                "required_skills": [
                    "Python",
                    "Machine Learning",
                    "SQL",
                    "Pandas",
                    "NumPy",
                    "NLP",
                    "Git",
                    "Communication",
                ],
                "description": dataset_loader.SAMPLE_JD_JUNIOR_AI_ML,
                "status": "Active",
                "created_at": time.strftime("%Y-%m-%d"),
                "source": "Kaggle Mode",
            }
        )
    _KAGGLE_JOBS_SEEDED = True


# -----------------------------
# Team DB helpers (Live mode)
# -----------------------------

def _team_db_available() -> tuple[bool, str]:
    try:
        from database.models import init_db  # noqa: F401
        return True, ""
    except Exception as exc:
        return False, str(exc)


def _get_team_db_session():
    from database.models import SessionLocal, init_db
    init_db()
    return SessionLocal()


def _team_job_to_ui(job: dict[str, Any]) -> dict[str, Any]:
    """Map a DB job (from get_jobs/get_job_with_candidates) to UI shape."""
    title = job.get("title") or job.get("job_title") or "Untitled Role"
    job_id = job.get("job_id") or job.get("id")
    required = job.get("required_skills") or []
    preferred = job.get("preferred_skills") or []
    # Merge for display; keep required first.
    all_skills = list(dict.fromkeys([*required, *preferred]))
    return {
        "job_id": str(job_id),
        "title": title,
        "department": job.get("department") or "General",
        "location": job.get("location") or "Not specified",
        "experience_level": job.get("experience_level") or "Not specified",
        "required_skills": required,
        "preferred_skills": preferred,
        "description": job.get("description") or job.get("job_description") or "",
        "status": job.get("status") or "Active",
        "created_at": str(job.get("created_at") or ""),
        "source": "Team DB",
        "_all_skills": all_skills,
    }


def _team_candidate_to_ui(cand: dict[str, Any], job: dict[str, Any], index: int) -> dict[str, Any]:
    """Map a team DB candidate/evaluation record to the HR Dashboard UI shape."""
    scores = cand.get("scores") or {}
    # Support both nested scores dict and flat fields.
    final = scores.get("final", cand.get("final_score", 0))
    required_skill_score = scores.get("required_skills", cand.get("required_skill_score", 0))
    preferred_skill_score = scores.get("preferred_skills", cand.get("preferred_skill_score", 0))
    semantic_score = scores.get("semantic", cand.get("semantic_score", 0))
    experience_score = scores.get("experience", cand.get("experience_score", 0))

    matched_required = list(cand.get("matched_required_skills") or [])
    missing_required = list(cand.get("missing_required_skills") or [])
    matched_preferred = list(cand.get("matched_preferred_skills") or [])
    missing_preferred = list(cand.get("missing_preferred_skills") or [])

    # UI uses single matched/missing lists; keep required prominent.
    matched = list(dict.fromkeys([*matched_required, *matched_preferred]))
    missing = list(dict.fromkeys([*missing_required, *missing_preferred]))

    # Build a skills score that reflects required-skill coverage when available.
    if matched_required or missing_required:
        denom = len(matched_required) + len(missing_required)
        skills_score = int(round((len(matched_required) / denom) * 100)) if denom else int(round(float(required_skill_score or 0)))
    else:
        skills_score = int(round(float(required_skill_score or 0)))

    # Experience/education are not fully modeled in team DB; map honestly.
    exp_score = int(round(float(experience_score or 0)))
    # Use semantic as a proxy for "education/profile completeness" only when no other signal exists.
    edu_score = int(round(float(semantic_score or 0))) if semantic_score else 0
    overall = int(round(float(final or 0)))

    # Derive years_experience from raw fields if present.
    years = cand.get("years_experience")
    if years is None:
        years = 0.0
        for exp in (cand.get("experience") or []):
            months = exp.get("duration_months")
            if isinstance(months, (int, float)) and months > 0:
                years += float(months) / 12.0
        years = round(years, 1)

    education = cand.get("education") or "Not specified"
    education_details = cand.get("education_details") or education
    if isinstance(education, list):
        if education:
            first = education[0]
            education_details = ", ".join(str(x) for x in [first.get("degree"), first.get("field"), first.get("institution")] if x) or "Not specified"
            education = first.get("degree") or "Not specified"
        else:
            education = "Not specified"
            education_details = "Not specified"

    projects = cand.get("projects") or []
    if projects and isinstance(projects[0], dict):
        projects = [p.get("name") or p.get("title") or str(p) for p in projects]

    summary = cand.get("summary") or cand.get("ai_summary") or ""
    rank = cand.get("rank") or index

    # Interview kit generated in the pipeline by the Interview Question Agent.
    interview_questions = cand.get("interview_questions") or {}
    interview_kit = interview_questions.get("kit") if isinstance(interview_questions, dict) else None

    recs: list[str] = []
    for m in missing_required[:4]:
        recs.append(f"Close required skill gap: {m} (project or certification).")
    for m in missing_preferred[:2]:
        if m not in missing_required:
            recs.append(f"Strengthen preferred skill: {m}.")
    if not recs:
        recs.append("Strong alignment. Prepare role-specific project stories and metrics.")

    name = cand.get("name") or os.path.splitext(str(cand.get("filename") or f"Candidate {index}"))[0]
    candidate_id = str(cand.get("candidate_id") or cand.get("id") or f"TEAM-{job.get('job_id', 'JOB')}-{index:04d}")

    return {
        "candidate_id": candidate_id,
        "job_id": str(job.get("job_id") or job.get("id") or ""),
        "name": name,
        "email": cand.get("email") or "Not detected",
        "location": cand.get("location") or "Not specified",
        "years_experience": float(years or 0.0),
        "education": education,
        "education_details": education_details,
        "rank": rank,
        "overall_score": overall,
        "section_scores": {
            "skills": skills_score,
            "experience": exp_score,
            "education": edu_score if edu_score else min(100, 60 + skills_score // 5),
        },
        "matched_skills": matched,
        "missing_skills": missing,
        "matched_required_skills": matched_required,
        "missing_required_skills": missing_required,
        "matched_preferred_skills": matched_preferred,
        "missing_preferred_skills": missing_preferred,
        "projects": projects,
        "resume_summary": summary,
        "resume_text": cand.get("resume_text") or summary,
        "input_source": cand.get("input_source") or "text",
        "ocr": cand.get("ocr"),
        "parse_error": cand.get("parse_error"),
        "interview_questions": interview_questions,
        "interview_kit": interview_kit,
        "duplicate_flag": bool(cand.get("duplicate_flag") or cand.get("is_duplicate")),
        "duplicate_of": cand.get("duplicate_of"),
        "upskilling_recommendations": recs,
        "source": "Team DB",
        "source_type": "team_db",
        "dataset_category": "TEAM_DB",
        "dataset_category_display": "Team DB",
        "semantic_match": round(float(semantic_score or 0), 1),
    }


def _team_get_jobs() -> list[dict[str, Any]]:
    from database.models import get_jobs as db_get_jobs, get_job_with_candidates
    db = _get_team_db_session()
    try:
        jobs = db_get_jobs(db)
        out: list[dict[str, Any]] = []
        for j in jobs:
            # Enrich with details when available.
            detail = get_job_with_candidates(db, j["id"])
            if detail:
                # detail has id/job_title/candidates; no description/skills stored in get_job_with_candidates return
                # fetch raw job for skills/description.
                from database.models import Job
                raw = db.query(Job).filter(Job.id == j["id"]).first()
                merged = {
                    "id": j["id"],
                    "job_id": j["id"],
                    "title": j.get("job_title") or (raw.job_title if raw else ""),
                    "job_title": j.get("job_title") or (raw.job_title if raw else ""),
                    "created_at": j.get("created_at"),
                    "description": raw.job_description if raw else "",
                    "required_skills": _safe_json_list(raw.required_skills) if raw else [],
                    "preferred_skills": _safe_json_list(raw.preferred_skills) if raw else [],
                }
                out.append(_team_job_to_ui(merged))
            else:
                out.append(_team_job_to_ui(j))
        return out
    finally:
        db.close()


def _safe_json_list(value: Any) -> list[str]:
    import json
    if isinstance(value, list):
        return [str(x) for x in value]
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
        except Exception:
            return []
    return []


def _team_create_job(job_payload: dict[str, Any]) -> dict[str, Any]:
    from database.models import save_job
    db = _get_team_db_session()
    try:
        jd_data = {
            "job_title": job_payload.get("title", "Untitled Role"),
            "jd_text": job_payload.get("description", ""),
            "required_skills": job_payload.get("required_skills", []),
            "preferred_skills": job_payload.get("preferred_skills", []),
        }
        job = save_job(db, jd_data)
        db.commit()
        return _team_job_to_ui({
            "id": job.id,
            "job_id": job.id,
            "title": job.job_title,
            "job_title": job.job_title,
            "description": job.job_description,
            "required_skills": _safe_json_list(job.required_skills),
            "preferred_skills": _safe_json_list(job.preferred_skills),
            "created_at": job.created_at.isoformat() if job.created_at else "",
            "department": job_payload.get("department") or "General",
            "location": job_payload.get("location") or "Not specified",
            "experience_level": job_payload.get("experience_level") or "Not specified",
        })
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def _team_get_candidates(job_id: str) -> list[dict[str, Any]]:
    from database.models import get_job_with_candidates
    db = _get_team_db_session()
    try:
        # job_id may be stringified int
        try:
            jid = int(str(job_id))
        except Exception:
            jid = job_id
        result = get_job_with_candidates(db, jid)
        if not result:
            return []
        job = _team_job_to_ui(result)
        candidates = result.get("candidates") or []
        mapped: list[dict[str, Any]] = []
        for i, c in enumerate(candidates, start=1):
            mapped.append(_team_candidate_to_ui(c, job, i))
        # Ensure rank ordering.
        mapped.sort(key=lambda x: (x.get("rank") or 9999, -x.get("overall_score", 0)))
        for i, c in enumerate(mapped, start=1):
            c["rank"] = c.get("rank") or i
        return mapped
    finally:
        db.close()


def _team_upload_resumes(job_id: str, files: list[Any], progress_callback: Callable[[int, int, dict[str, Any]], None] | None = None) -> dict[str, Any]:
    """
    Team mode upload:
    - If FastAPI /api/analyze is reachable, send files there (team pipeline).
    - Else parse locally, score against job description/skills, and persist to DB.
    """
    # Try FastAPI analyze first (full team pipeline) if server is up.
    try:
        # Generous timeout: falling back silently skips OCR and the team pipeline.
        health = requests.get(_url("/api/health"), timeout=max(5, API_TIMEOUT_SECONDS // 3))
        api_up = health.ok
    except Exception:
        api_up = False

    if api_up:
        # Need job details for title/description.
        job = None
        for j in get_jobs():
            if str(j.get("job_id")) == str(job_id):
                job = j
                break
        if not job:
            raise APIClientError(f"Job {job_id} not found for upload.")
        multipart = []
        for fobj in files:
            filename = getattr(fobj, "name", "resume.pdf")
            content = fobj.getvalue() if hasattr(fobj, "getvalue") else fobj.read()
            multipart.append(("resumes", (filename, content, "application/octet-stream")))
        data = {
            "job_title": job.get("title", ""),
            "job_description": job.get("description", ""),
        }
        # Store results under the job selected in the dashboard (not a new job).
        if str(job_id).isdigit():
            data["job_id"] = str(job_id)
        # Include skills in JD text hint if description is sparse.
        if not data["job_description"].strip():
            skills = ", ".join(job.get("required_skills") or [])
            data["job_description"] = f"Required skills: {skills}"
        try:
            resp = requests.post(_url("/api/analyze"), data=data, files=multipart, timeout=max(API_TIMEOUT_SECONDS, 300))
            resp.raise_for_status()
            payload = resp.json() if resp.content else {}
        except Exception as exc:
            raise APIClientError(f"Team analyze API failed: {exc}") from exc

        # Report what actually happened to each file (text, OCR, or unreadable).
        by_file = {c.get("filename"): c for c in (payload.get("candidates") or [])} if isinstance(payload, dict) else {}
        skipped = {f.get("filename"): f.get("reason") for f in (payload.get("skipped_files") or [])} if isinstance(payload, dict) else {}
        results = []
        total = len(files)
        success = failed = 0
        for i, fobj in enumerate(files, start=1):
            filename = getattr(fobj, "name", f"resume_{i}.pdf")
            cand = by_file.get(filename) or {}
            ocr = cand.get("ocr") or {}
            if not cand:
                status, message = "Failed", skipped.get(filename) or "Not returned by the pipeline (empty file?)."
            elif cand.get("parse_error"):
                status, message = "Failed", str(cand["parse_error"])
            elif str(cand.get("input_source", "")).startswith("ocr"):
                conf = ocr.get("confidence")
                status = "Scanned OCR Used"
                message = f"OCR ({ocr.get('engine')}), confidence {conf}%. Rank #{cand.get('rank')}." if conf is not None else f"OCR ({ocr.get('engine')}). Rank #{cand.get('rank')}."
            else:
                status, message = "Success", f"Analyzed by team pipeline. Rank #{cand.get('rank')}."
            if status == "Failed":
                failed += 1
            else:
                success += 1
            row = {"filename": filename, "status": status, "message": message}
            results.append(row)
            if progress_callback:
                progress_callback(i, total, row)
        return {"job_id": str(job_id), "total_files": total, "processed": total, "success": success, "failed": failed, "results": results, "raw": payload}

    # Fallback: local parse + score + persist to DB.
    from database.models import Candidate, Evaluation, get_or_create_candidate
    import json as _json

    job = None
    db = _get_team_db_session()
    try:
        # resolve job
        from database.models import Job
        try:
            jid_int = int(str(job_id))
        except Exception:
            jid_int = None
        raw_job = db.query(Job).filter(Job.id == jid_int).first() if jid_int is not None else None
        if not raw_job:
            raise APIClientError(f"Job {job_id} not found in team DB.")
        job = _team_job_to_ui({
            "id": raw_job.id,
            "job_id": raw_job.id,
            "title": raw_job.job_title,
            "job_title": raw_job.job_title,
            "description": raw_job.job_description,
            "required_skills": _safe_json_list(raw_job.required_skills),
            "preferred_skills": _safe_json_list(raw_job.preferred_skills),
            "created_at": raw_job.created_at.isoformat() if raw_job.created_at else "",
        })

        results: list[dict[str, Any]] = []
        total = len(files)
        success = 0
        failed = 0

        for idx, uploaded in enumerate(files, start=1):
            filename = getattr(uploaded, "name", f"resume_{idx}.pdf")
            lower = filename.lower()
            try:
                raw = uploaded.getvalue() if hasattr(uploaded, "getvalue") else uploaded.read()
                text = ""
                if lower.endswith((".txt", ".md")):
                    text = raw.decode("utf-8", errors="ignore") if isinstance(raw, bytes) else str(raw)
                elif lower.endswith(".pdf"):
                    try:
                        from pypdf import PdfReader  # type: ignore
                        import io
                        reader = PdfReader(io.BytesIO(raw))
                        parts = []
                        for page in reader.pages[:10]:
                            parts.append(page.extract_text() or "")
                        text = "\n".join(parts)
                    except Exception:
                        text = ""
                elif lower.endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp")):
                    # Images need OCR, which only the team pipeline (FastAPI) runs.
                    raise APIClientError("Image resume needs OCR: start the backend API (python backend/main.py) and retry.")
                elif lower.endswith(".docx"):
                    try:
                        import docx  # type: ignore
                        import io
                        doc = docx.Document(io.BytesIO(raw))
                        text = "\n".join(p.text for p in doc.paragraphs)
                    except Exception:
                        text = ""

                if not text.strip():
                    base = os.path.splitext(os.path.basename(filename))[0].replace("_", " ").replace("-", " ")
                    text = f"{base}\nResume uploaded ({filename}). Limited text extracted."

                profile = dataset_loader.parse_resume_text(text=text, category="UPLOADED", resume_id=f"UP-{idx}", source="Uploaded Resume")
                if profile.get("name", "").startswith("Candidate "):
                    cleaned = " ".join(re_split_name(os.path.splitext(filename)[0]))
                    if cleaned:
                        profile["name"] = cleaned
                profile["filename"] = filename
                scored = dataset_loader.score_profile_against_job(profile, job)

                # Persist candidate + evaluation.
                file_hash = __import__("hashlib").sha256(raw if isinstance(raw, bytes) else str(raw).encode("utf-8")).hexdigest()
                candidate_data = {
                    "filename": filename,
                    "file_hash": file_hash,
                    "personal_info": {"name": profile.get("name"), "email": profile.get("email") if profile.get("email") and "example.com" not in profile.get("email") else None, "phone": None},
                    "skills": profile.get("skills", []),
                    "education": [],
                    "experience": [],
                }
                candidate, is_dup = get_or_create_candidate(db, candidate_data)
                # Manual evaluation upsert (save_evaluation expects certain keys)
                existing = db.query(Evaluation).filter(Evaluation.candidate_id == candidate.id, Evaluation.job_id == raw_job.id).first()
                eval_payload = dict(
                    semantic_score=float(scored.get("semantic_match", 0)),
                    required_skill_score=float(scored["section_scores"]["skills"]),
                    preferred_skill_score=0.0,
                    experience_score=float(scored["section_scores"]["experience"]),
                    final_score=float(scored["overall_score"]),
                    rank=None,
                    matched_required_skills=_json.dumps(scored.get("matched_skills", [])),
                    missing_required_skills=_json.dumps(scored.get("missing_skills", [])),
                    matched_preferred_skills=_json.dumps([]),
                    missing_preferred_skills=_json.dumps([]),
                    summary=profile.get("resume_summary", ""),
                )
                if existing:
                    for k, v in eval_payload.items():
                        setattr(existing, k, v)
                else:
                    db.add(Evaluation(candidate_id=candidate.id, job_id=raw_job.id, **eval_payload))
                db.flush()

                status = "Success"
                message = "Parsed locally and saved to team DB." + (" (duplicate resume detected)" if is_dup else "")
                success += 1
            except Exception as exc:
                status = "Failed"
                message = f"Parse/save failed: {exc}"
                failed += 1

            row = {"filename": filename, "status": status, "message": message}
            results.append(row)
            if progress_callback:
                progress_callback(idx, total, row)

        # Re-rank evaluations for this job by final_score.
        evals = db.query(Evaluation).filter(Evaluation.job_id == raw_job.id).all()
        evals.sort(key=lambda e: (-(e.final_score or 0), e.id))
        for i, ev in enumerate(evals, start=1):
            ev.rank = i
        db.commit()

        return {"job_id": str(job_id), "total_files": total, "processed": total, "success": success, "failed": failed, "results": results}
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def get_jobs() -> list[dict[str, Any]]:
    """Fetch jobs for the active data source mode."""
    if DATA_SOURCE_MODE == "mock":
        return mock_data.get_jobs()
    if DATA_SOURCE_MODE == "kaggle":
        _ensure_kaggle_seed()
        return [dict(j) for j in _KAGGLE_JOBS]
    if DATA_SOURCE_MODE in {"team", "fastapi"}:
        # Prefer direct DB (team requirement). Fallback to FastAPI if DB unavailable.
        db_ok, _ = _team_db_available()
        if db_ok:
            try:
                return _team_get_jobs()
            except Exception as exc:
                # Fallback to HTTP API
                try:
                    data = _request("GET", "/jobs")
                    if isinstance(data, list):
                        # normalize
                        return [_team_job_to_ui(j) if "job_title" in j or "id" in j else j for j in data]
                except Exception:
                    raise APIClientError(f"Team DB/Backend unavailable: {exc}") from exc
        data = _request("GET", "/jobs")
        return data if isinstance(data, list) else []
    data = _request("GET", "/jobs")
    return data if isinstance(data, list) else []


def create_job(job_payload: dict[str, Any]) -> dict[str, Any]:
    """Create a job posting."""
    if DATA_SOURCE_MODE == "mock":
        job_id = f"JOB-{int(time.time()) % 100000:05d}"
        job = {
            "job_id": job_id,
            "title": job_payload.get("title", "Untitled Role"),
            "department": job_payload.get("department", "General"),
            "location": job_payload.get("location", "Remote"),
            "experience_level": job_payload.get("experience_level", "Not specified"),
            "required_skills": job_payload.get("required_skills", []),
            "description": job_payload.get("description", ""),
            "status": "Active",
            "created_at": time.strftime("%Y-%m-%d"),
        }
        return mock_data.add_job(job)

    if DATA_SOURCE_MODE == "kaggle":
        job_id = f"JOB-KAGGLE-{int(time.time()) % 100000:05d}"
        job = {
            "job_id": job_id,
            "title": job_payload.get("title", "Untitled Role"),
            "department": job_payload.get("department", "General"),
            "location": job_payload.get("location", "Remote"),
            "experience_level": job_payload.get("experience_level", "Not specified"),
            "required_skills": job_payload.get("required_skills", []),
            "description": job_payload.get("description", ""),
            "status": "Active",
            "created_at": time.strftime("%Y-%m-%d"),
            "source": "Kaggle Mode",
        }
        _KAGGLE_JOBS.insert(0, job)
        _KAGGLE_CANDIDATES_BY_JOB.setdefault(job_id, [])
        return dict(job)

    if DATA_SOURCE_MODE in {"team", "fastapi"}:
        db_ok, db_err = _team_db_available()
        if db_ok:
            try:
                return _team_create_job(job_payload)
            except Exception as exc:
                raise APIClientError(f"Failed to save job to team DB: {exc}") from exc
        # HTTP fallback
        return _request("POST", "/jobs", json=job_payload)

    return _request("POST", "/jobs", json=job_payload)


def upload_resumes(
    job_id: str,
    files: list[Any],
    progress_callback: Callable[[int, int, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """
    Upload resumes for a job (bulk). Behavior depends on mode.
    """
    if DATA_SOURCE_MODE in {"mock", "kaggle"}:
        results: list[dict[str, Any]] = []
        total = len(files)
        success = 0
        failed = 0

        for idx, uploaded in enumerate(files, start=1):
            filename = getattr(uploaded, "name", f"resume_{idx}.pdf")
            lower = filename.lower()
            time.sleep(0.05)

            if lower.endswith((".pdf", ".docx", ".txt", ".md")):
                if "scan" in lower or "ocr" in lower or "image" in lower:
                    status = "Scanned OCR Used"
                    message = "Scanned document detected. OCR extraction completed (simulated)."
                    success += 1
                elif "corrupt" in lower or "error" in lower:
                    status = "Failed"
                    message = "Unable to parse file content (corrupted or unsupported layout)."
                    failed += 1
                else:
                    status = "Success"
                    message = "Parsed and scored successfully."
                    success += 1
            else:
                status = "Failed"
                message = "Unsupported file type. Allowed: PDF, DOCX, TXT, MD."
                failed += 1

            row = {"filename": filename, "status": status, "message": message}
            results.append(row)
            if progress_callback:
                progress_callback(idx, total, row)

        # In kaggle mode, also create basic candidate entries from uploaded files so they appear in rankings.
        if DATA_SOURCE_MODE == "kaggle":
            _ingest_uploaded_files_as_candidates(job_id, files, results)

        return {
            "job_id": job_id,
            "total_files": total,
            "processed": total,
            "success": success,
            "failed": failed,
            "results": results,
        }

    if DATA_SOURCE_MODE in {"team", "fastapi"}:
        return _team_upload_resumes(job_id, files, progress_callback=progress_callback)

    multipart = []
    for f in files:
        filename = getattr(f, "name", "resume.pdf")
        content = f.getvalue() if hasattr(f, "getvalue") else f.read()
        multipart.append(("files", (filename, content)))
    data = _request("POST", f"/upload-resumes?job_id={job_id}", files=multipart)
    return data if isinstance(data, dict) else {"job_id": job_id, "results": [], "total_files": len(files)}


def _ingest_uploaded_files_as_candidates(job_id: str, files: list[Any], results: list[dict[str, Any]]) -> None:
    """Best-effort: turn uploaded files into scored candidates in kaggle mode."""
    job = next((j for j in _KAGGLE_JOBS if j.get("job_id") == job_id), None)
    if not job:
        return
    existing = _KAGGLE_CANDIDATES_BY_JOB.setdefault(job_id, [])
    next_index = len(existing) + 1
    for f, res in zip(files, results):
        if res.get("status") == "Failed":
            continue
        filename = getattr(f, "name", f"resume_{next_index}.pdf")
        text = ""
        # Try to read plain-text uploads; for PDFs/DOCX we fall back to filename-based stub.
        try:
            if filename.lower().endswith((".txt", ".md")):
                raw = f.getvalue() if hasattr(f, "getvalue") else f.read()
                if isinstance(raw, bytes):
                    text = raw.decode("utf-8", errors="ignore")
                else:
                    text = str(raw)
            elif filename.lower().endswith(".pdf"):
                # Attempt pypdf extraction if available.
                try:
                    from pypdf import PdfReader  # type: ignore
                    import io
                    raw = f.getvalue() if hasattr(f, "getvalue") else f.read()
                    reader = PdfReader(io.BytesIO(raw))
                    parts = []
                    for page in reader.pages[:10]:
                        parts.append(page.extract_text() or "")
                    text = "\n".join(parts)
                except Exception:
                    text = ""
        except Exception:
            text = ""

        if not text.strip():
            # Minimal stub so the candidate still appears; score will be low but visible.
            base = os.path.splitext(os.path.basename(filename))[0].replace("_", " ").replace("-", " ")
            text = f"{base}\nResume uploaded as {filename}. Skills and experience not fully parsed in local demo mode."

        profile = dataset_loader.parse_resume_text(
            text=text,
            category="UPLOADED",
            resume_id=f"UP-{next_index}",
            source="Uploaded PDF",
        )
        # Prefer filename-derived name when parser falls back to generic.
        if profile.get("name", "").startswith("Candidate "):
            base = os.path.splitext(os.path.basename(filename))[0]
            cleaned = " ".join([p for p in re_split_name(base) if p])
            if cleaned:
                profile["name"] = cleaned[:60]
        profile["filename"] = filename
        cand = dataset_loader.build_candidate_from_profile(profile, job, rank=0, index=next_index)
        cand["source"] = "Uploaded PDF"
        cand["source_type"] = "uploaded_pdf"
        cand["dataset_category"] = "UPLOADED"
        cand["dataset_category_display"] = "Uploaded PDF"
        existing.append(cand)
        next_index += 1

    # Re-rank
    existing.sort(key=lambda c: (c.get("overall_score", 0), c.get("section_scores", {}).get("skills", 0)), reverse=True)
    for i, c in enumerate(existing, start=1):
        c["rank"] = i
        c["candidate_id"] = f"DS-{job_id}-{i:04d}"


def get_candidates(job_id: str) -> list[dict[str, Any]]:
    """Fetch ranked candidates for a job."""
    if DATA_SOURCE_MODE == "mock":
        return mock_data.get_candidates(job_id)
    if DATA_SOURCE_MODE == "kaggle":
        cands = list(_KAGGLE_CANDIDATES_BY_JOB.get(job_id, []))
        cands.sort(key=lambda c: c.get("rank", 999))
        return cands
    if DATA_SOURCE_MODE in {"team", "fastapi"}:
        db_ok, _ = _team_db_available()
        if db_ok:
            try:
                return _team_get_candidates(job_id)
            except Exception as exc:
                # Fallback to API
                try:
                    data = _request("GET", f"/candidates/{job_id}")
                    return data if isinstance(data, list) else []
                except Exception:
                    raise APIClientError(f"Failed to load candidates from team DB: {exc}") from exc
        data = _request("GET", f"/candidates/{job_id}")
        return data if isinstance(data, list) else []
    data = _request("GET", f"/candidates/{job_id}")
    return data if isinstance(data, list) else []


def set_candidates_for_job(job_id: str, candidates: list[dict[str, Any]]) -> None:
    """Replace candidates for a job (kaggle/local mode)."""
    _KAGGLE_CANDIDATES_BY_JOB[job_id] = list(candidates)


def append_candidates_for_job(job_id: str, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Append candidates and re-rank (kaggle/local mode)."""
    existing = _KAGGLE_CANDIDATES_BY_JOB.setdefault(job_id, [])
    existing.extend(candidates)
    existing.sort(key=lambda c: (c.get("overall_score", 0), c.get("section_scores", {}).get("skills", 0)), reverse=True)
    for i, c in enumerate(existing, start=1):
        c["rank"] = i
        c["candidate_id"] = f"DS-{job_id}-{i:04d}"
    return existing


def get_bias_report(job_id: str) -> dict[str, Any]:
    """Fetch/generate bias report for a job."""
    if DATA_SOURCE_MODE == "mock":
        return mock_data.get_bias_report(job_id)
    if DATA_SOURCE_MODE == "kaggle":
        return dataset_loader.build_bias_report(_KAGGLE_CANDIDATES_BY_JOB.get(job_id, []), job_id)
    if DATA_SOURCE_MODE in {"team", "fastapi"}:
        # Compute from active candidate pool (DB-backed) for transparency.
        try:
            cands = get_candidates(job_id)
            return dataset_loader.build_bias_report(cands, str(job_id))
        except Exception:
            data = _request("GET", f"/bias-report/{job_id}")
            return data if isinstance(data, dict) else {}
    data = _request("GET", f"/bias-report/{job_id}")
    return data if isinstance(data, dict) else {}


def generate_questions(job_id: str, candidate_id: str) -> dict[str, Any]:
    """Request interview question generation from backend."""
    if DATA_SOURCE_MODE in {"mock", "kaggle", "team"}:
        return {
            "job_id": job_id,
            "candidate_id": candidate_id,
            "questions": None,
            "message": "Local mode: use interview_generator.generate_interview_kit().",
        }
    return _request("POST", "/generate-questions", json={"job_id": job_id, "candidate_id": candidate_id})


def get_dataset_status() -> dict[str, Any]:
    """Expose Kaggle dataset availability for the UI."""
    return dataset_loader.get_dataset_status()


def load_kaggle_candidates(job: dict[str, Any], category: str, limit: int, source_kind: str = "csv") -> list[dict[str, Any]]:
    """Load candidates from Kaggle CSV or local PDFs and store them for the job."""
    if source_kind == "pdf":
        candidates = dataset_loader.load_candidates_from_local_pdfs(job=job, category=category, limit=limit)
    else:
        candidates = dataset_loader.load_candidates_from_csv(job=job, category=category, limit=limit)
    set_candidates_for_job(job["job_id"], candidates)
    return candidates


def get_sample_job_description() -> str:
    return dataset_loader.SAMPLE_JD_JUNIOR_AI_ML
