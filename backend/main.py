"""
TalentLens - AI Resume Screening API

Architecture:
    Streamlit
        ↓
    FastAPI
        ↓
    GRAPH.invoke()
        ↓
    LangGraph
        ↓
    SQLite

NO LangFlow.
NO LangFlow server.
"""

from pathlib import Path
from typing import List
from datetime import datetime, timezone
from contextlib import asynccontextmanager

import hashlib
import logging
import sys
import json

from fastapi import (
    FastAPI,
    File,
    Form,
    UploadFile,
    HTTPException,
    Body,
)

from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
from sqlalchemy import text


# ============================================================
# PROJECT PATH
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

load_dotenv(BASE_DIR / ".env")


# ============================================================
# LANGGRAPH
# ============================================================

from core.graph import GRAPH
from integration.resume_input import SUPPORTED_EXTENSIONS
from integration.ocr_agent import ocr_status


# ============================================================
# DATABASE
# ============================================================

from database.models import (
    init_db,
    SessionLocal,
    persist_results,
)


# ============================================================
# DIRECTORIES
# ============================================================

UPLOADS_DIR = BASE_DIR / "uploads"

UPLOADS_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


# ============================================================
# FASTAPI LIFESPAN
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info("=" * 60)
    logger.info("TalentLens AI Resume Screening API")
    logger.info("Orchestration : LangGraph")
    logger.info("LangFlow      : NOT USED")
    logger.info("Embeddings    : BGE-M3")
    logger.info("LLM           : Ollama")
    logger.info("Database      : SQLite")
    logger.info("=" * 60)

    # Initialize database
    init_db()

    # Persistent shortlist storage uses the SAME SQLite database/session
    # configured by database.models. This survives API/Streamlit restarts.
    db = SessionLocal()
    try:
        db.execute(text("""
            CREATE TABLE IF NOT EXISTS shortlisted_candidates (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                candidate_id TEXT NOT NULL,
                candidate_name TEXT NOT NULL,
                job_title TEXT NOT NULL,
                final_score REAL DEFAULT 0,
                rank INTEGER,
                shortlisted_at TEXT NOT NULL,
                candidate_data TEXT NOT NULL,
                report TEXT
            )
        """))
        db.execute(text("""
            CREATE UNIQUE INDEX IF NOT EXISTS uq_shortlisted_candidate_job
            ON shortlisted_candidates(candidate_id, job_title)
        """))
        db.commit()
    finally:
        db.close()

    logger.info(
        "SQLite database initialized successfully."
    )

    # Check graph
    if GRAPH is None:
        raise RuntimeError(
            "GRAPH is not initialized."
        )

    logger.info(
        "LangGraph initialized successfully."
    )

    # Application is running
    yield

    logger.info(
        "TalentLens API shutting down."
    )


# ============================================================
# FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="TalentLens - AI Resume Screening API",
    description=(
        "AI Resume Screening using "
        "LangGraph, BGE-M3, Ollama and SQLite."
    ),
    version="3.0.0",
    lifespan=lifespan,
)


# ============================================================
# CORS
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# HEALTH
# ============================================================

@app.get("/api/health")
async def health():

    ollama_status = "not_running"

    try:
        import requests

        import os

        # 127.0.0.1 instead of "localhost": on Windows a refused "localhost"
        # connection first tries IPv6 and takes ~4 s, which made /api/health
        # slower than the dashboard's health-check timeout.
        ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").replace("://localhost", "://127.0.0.1")
        response = requests.get(
            f"{ollama_url}/api/tags",
            timeout=1,
        )

        if response.ok:
            ollama_status = "ok"
        else:
            ollama_status = "error"

    except Exception:
        ollama_status = "not_running"

    return {
        "status": "ok",
        "graph": "LangGraph",
        "langflow": "not_used",
        "ollama": ollama_status,
        "ocr": ocr_status(),
        "database": "SQLite",
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
    }


# ============================================================
# ANALYZE
# ============================================================

@app.post("/api/analyze")
async def analyze_candidates(

    job_title: str = Form(...),

    job_description: str = Form(...),

    resumes: List[UploadFile] = File(...),

    semantic_weight: float = Form(0.50),

    required_skill_weight: float = Form(0.30),

    preferred_skill_weight: float = Form(0.10),

    experience_weight: float = Form(0.10),

    shortlist_size: int = Form(5),

    # Optional: store results under an existing job (HR dashboard "team" mode)
    job_id: int | None = Form(None),
):

    # --------------------------------------------------------
    # Validate job
    # --------------------------------------------------------

    if not job_title.strip():

        raise HTTPException(
            status_code=400,
            detail="Job title is required.",
        )

    if not job_description.strip():

        raise HTTPException(
            status_code=400,
            detail="Job description is required.",
        )

    # --------------------------------------------------------
    # Validate resumes
    # --------------------------------------------------------

    if not resumes:

        raise HTTPException(
            status_code=400,
            detail="At least one resume is required.",
        )

    # --------------------------------------------------------
    # Validate weights
    # --------------------------------------------------------

    total_weight = (
        semantic_weight
        + required_skill_weight
        + preferred_skill_weight
        + experience_weight
    )

    if abs(total_weight - 1.0) > 0.01:

        raise HTTPException(
            status_code=400,
            detail=(
                "Scoring weights must sum to 1.0. "
                f"Current value: {total_weight:.2f}"
            ),
        )

    # --------------------------------------------------------
    # Validate shortlist
    # --------------------------------------------------------

    if shortlist_size < 1:

        raise HTTPException(
            status_code=400,
            detail="Shortlist size must be at least 1.",
        )

    # ========================================================
    # READ RESUMES
    # ========================================================

    graph_resumes = []
    skipped_files = []

    for upload in resumes:

        filename = (
            upload.filename
            or "unknown_resume"
        )

        extension = Path(
            filename
        ).suffix.lower()

        if extension not in SUPPORTED_EXTENSIONS:
            # Skip just this file; one bad file must not reject the whole batch.
            skipped_files.append({
                "filename": filename,
                "reason": (
                    f"Unsupported file type '{extension}'. Supported: "
                    + ", ".join(sorted(SUPPORTED_EXTENSIONS))
                ),
            })
            continue

        content = await upload.read()

        if not content:
            continue

        # ----------------------------------------------------
        # Hash
        # ----------------------------------------------------

        file_hash = hashlib.sha256(
            content
        ).hexdigest()

        short_hash = file_hash[:12]

        safe_filename = Path(
            filename
        ).name

        saved_path = (
            UPLOADS_DIR
            / f"{short_hash}_{safe_filename}"
        )

        saved_path.write_bytes(
            content
        )

        # ----------------------------------------------------
        # LangGraph input
        # ----------------------------------------------------

        graph_resumes.append(
            {
                "filename": filename,
                "content": content,
                "file_hash": file_hash,
                "saved_path": str(saved_path),
            }
        )

    if not graph_resumes:

        raise HTTPException(
            status_code=400,
            detail="No valid resumes were uploaded."
            + (" " + "; ".join(f"{f['filename']}: {f['reason']}" for f in skipped_files) if skipped_files else ""),
        )

    # ========================================================
    # LANGGRAPH
    # ========================================================

    try:

        logger.info(
            "Starting LangGraph..."
        )

        result_state = GRAPH.invoke(
            {
                "resumes": graph_resumes,

                "job_title":
                    job_title.strip(),

                "job_description":
                    job_description.strip(),

                "semantic_weight":
                    semantic_weight,

                "required_skill_weight":
                    required_skill_weight,

                "preferred_skill_weight":
                    preferred_skill_weight,

                "experience_weight":
                    experience_weight,

                "shortlist_size":
                    shortlist_size,
            }
        )

        if not isinstance(
            result_state,
            dict,
        ):

            raise RuntimeError(
                "LangGraph returned an invalid state."
            )

        result = result_state.get(
            "final_output"
        )

        if result is None:

            raise RuntimeError(
                "LangGraph did not return "
                "'final_output'."
            )

        logger.info(
            "LangGraph completed successfully."
        )

    except Exception as exc:

        logger.exception(
            "LangGraph execution failed."
        )

        raise HTTPException(
            status_code=500,
            detail=(
                "LangGraph execution failed: "
                f"{exc}"
            ),
        )

    # ========================================================
    # SQLITE
    # ========================================================

    try:

        db = SessionLocal()

        try:

            db_result = persist_results(
                db,
                result,
                job_id=job_id,
            )

            result["db"] = db_result

        finally:

            db.close()

    except Exception as exc:

        logger.exception(
            "Database persistence failed."
        )

        result["db_error"] = str(exc)

    result["skipped_files"] = skipped_files

    return result


# ============================================================
# SHORTLIST PERSISTENCE
# ============================================================

@app.get("/api/shortlist")
def get_shortlist():
    """Return the persistent shortlist from the application's SQLite DB."""
    db = SessionLocal()
    try:
        rows = db.execute(text("""
            SELECT id, candidate_id, candidate_name, job_title,
                   final_score, rank, shortlisted_at, candidate_data, report
            FROM shortlisted_candidates
            ORDER BY id DESC
        """)).mappings().all()

        output = []
        for row in rows:
            item = dict(row)
            try:
                item["candidate"] = json.loads(item.pop("candidate_data"))
            except Exception:
                item["candidate"] = {}
            item.pop("report", None)
            output.append(item)
        return output
    finally:
        db.close()


@app.post("/api/shortlist")
def add_to_shortlist(payload: dict = Body(...)):
    """Add/update one candidate in the persistent SQLite shortlist."""
    candidate = payload.get("candidate") or {}
    job_title = str(payload.get("job_title") or "").strip()
    report = str(payload.get("report") or "")
    candidate_id = str(
        payload.get("candidate_id")
        or candidate.get("file_hash")
        or candidate.get("filename")
        or candidate.get("name")
        or ""
    ).strip()

    if not candidate_id or not job_title:
        raise HTTPException(
            status_code=400,
            detail="candidate_id, candidate and job_title are required.",
        )

    candidate_name = str(
        candidate.get("name") or candidate.get("filename") or "Unknown candidate"
    )
    scores = candidate.get("scores") or {}
    final_score = float(scores.get("final", 0) or 0)
    rank = candidate.get("rank")
    now = datetime.now(timezone.utc).isoformat()
    candidate_json = json.dumps(candidate, ensure_ascii=False)

    db = SessionLocal()
    try:
        # Update an existing shortlist entry instead of creating duplicates.
        existing = db.execute(
            text("""
                SELECT id FROM shortlisted_candidates
                WHERE candidate_id = :candidate_id AND job_title = :job_title
            """),
            {"candidate_id": candidate_id, "job_title": job_title},
        ).scalar_one_or_none()

        if existing is None:
            db.execute(
                text("""
                    INSERT INTO shortlisted_candidates
                    (candidate_id, candidate_name, job_title, final_score, rank,
                     shortlisted_at, candidate_data, report)
                    VALUES (:candidate_id, :candidate_name, :job_title, :final_score,
                            :rank, :shortlisted_at, :candidate_data, :report)
                """),
                {
                    "candidate_id": candidate_id,
                    "candidate_name": candidate_name,
                    "job_title": job_title,
                    "final_score": final_score,
                    "rank": rank,
                    "shortlisted_at": now,
                    "candidate_data": candidate_json,
                    "report": report,
                },
            )
            action = "added"
        else:
            db.execute(
                text("""
                    UPDATE shortlisted_candidates
                    SET candidate_name = :candidate_name,
                        final_score = :final_score,
                        rank = :rank,
                        shortlisted_at = :shortlisted_at,
                        candidate_data = :candidate_data,
                        report = :report
                    WHERE id = :id
                """),
                {
                    "id": existing,
                    "candidate_name": candidate_name,
                    "final_score": final_score,
                    "rank": rank,
                    "shortlisted_at": now,
                    "candidate_data": candidate_json,
                    "report": report,
                },
            )
            action = "updated"

        db.commit()
        row_id = existing or db.execute(text("SELECT last_insert_rowid()")).scalar_one()
        return {"status": "ok", "action": action, "id": row_id}
    finally:
        db.close()


@app.delete("/api/shortlist/{shortlist_id}")
def delete_from_shortlist(shortlist_id: int):
    db = SessionLocal()
    try:
        result = db.execute(
            text("DELETE FROM shortlisted_candidates WHERE id = :id"),
            {"id": shortlist_id},
        )
        if result.rowcount == 0:
            raise HTTPException(status_code=404, detail="Shortlist entry not found.")
        db.commit()
        return {"status": "ok", "deleted_id": shortlist_id}
    finally:
        db.close()


# ============================================================
# JOBS
# ============================================================

@app.get("/api/jobs")
def jobs():

    from database.models import get_jobs

    db = SessionLocal()

    try:
        return get_jobs(db)

    finally:
        db.close()


# ============================================================
# SINGLE JOB
# ============================================================

@app.get("/api/jobs/{job_id}")
def get_job(job_id: int):

    from database.models import (
        get_job_with_candidates,
    )

    db = SessionLocal()

    try:

        result = get_job_with_candidates(
            db,
            job_id,
        )

        if not result:

            raise HTTPException(
                status_code=404,
                detail="Job not found.",
            )

        return result

    finally:

        db.close()


# ============================================================
# START SERVER
# ============================================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        reload=False,
    )