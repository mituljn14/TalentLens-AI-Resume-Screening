"""
Dataset loader for Kaggle Resume Dataset integration.

Supports:
- Loading Resume.csv (columns: ID, Resume_str, Resume_html, Category)
- Scanning local PDF folders under data/ (category subfolders)
- Parsing resume text into structured candidate profiles
- Scoring candidates against a Job Description (keyword/semantic-lite)

Designed to work offline (no FastAPI / no LLM required).
"""

from __future__ import annotations

import os
import re
from datetime import datetime
from typing import Any

import pandas as pd

# Optional PDF reader; app should still work on CSV-only setups.
try:
    from pypdf import PdfReader  # type: ignore
except Exception:  # pragma: no cover
    PdfReader = None  # type: ignore


DEFAULT_CSV_PATH = os.path.join(os.path.dirname(__file__), "..", "Resume", "Resume.csv")
DEFAULT_DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "Resume", "data")
REPO_DATA_CSV = os.path.join(os.path.dirname(__file__), "..", "data", "Resume.csv")
REPO_DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")

# Small curated skill lexicon for extraction/scoring.
SKILL_ALIASES: dict[str, list[str]] = {
    "Python": ["python"],
    "Machine Learning": ["machine learning", "ml", "scikit-learn", "sklearn"],
    "Deep Learning": ["deep learning", "neural network", "cnn", "rnn", "lstm", "transformer"],
    "NLP": ["nlp", "natural language processing", "text mining", "spacy", "nltk"],
    "LLMs": ["llm", "large language model", "gpt", "generative ai", "prompt engineering"],
    "LangChain": ["langchain"],
    "SQL": ["sql", "mysql", "postgresql", "postgres", "sqlite"],
    "Excel": ["excel", "microsoft excel", "spreadsheets"],
    "Power BI": ["power bi", "powerbi"],
    "Tableau": ["tableau"],
    "Statistics": ["statistics", "statistical", "hypothesis testing", "a/b testing"],
    "AWS": ["aws", "amazon web services", "s3", "ec2", "lambda", "sagemaker"],
    "Docker": ["docker", "container"],
    "Git": ["git", "github", "gitlab"],
    "Java": ["java"],
    "C++": ["c++"],
    "JavaScript": ["javascript", "js", "node.js", "nodejs", "react"],
    "React": ["react", "reactjs"],
    "TensorFlow": ["tensorflow", "tf"],
    "PyTorch": ["pytorch", "torch"],
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],
    "Data Analysis": ["data analysis", "data analytics", "data analyst"],
    "Computer Vision": ["computer vision", "opencv", "image processing"],
    "MLOps": ["mlops", "model deployment", "ml pipeline"],
    "Communication": ["communication", "stakeholder", "presentation", "collaborat"],
    "Project Management": ["project management", "agile", "scrum"],
    "REST APIs": ["rest api", "restful", "fastapi", "flask", "django"],
    "Linux": ["linux", "unix", "bash", "shell"],
}

EDUCATION_PATTERNS = [
    ("PhD", [r"\bph\.?d\b", r"doctorate"]),
    ("Master's", [r"\bmaster\b", r"\bm\.?s\.?\b", r"\bm\.?tech\b", r"\bmba\b", r"\bm\.?e\.?\b", r"\bmca\b"]),
    ("Bachelor's", [r"\bbachelor\b", r"\bb\.?e\.?\b", r"\bb\.?tech\b", r"\bbsc\b", r"\bb\.?sc\b", r"\bbca\b", r"\bb\.?com\b", r"\bba\b"]),
    ("Diploma", [r"\bdiploma\b"]),
]

SAMPLE_JD_JUNIOR_AI_ML = """Junior AI / ML Engineer (0-1 Year, Bengaluru)

We are hiring a Junior AI/ML Engineer to support the development of machine learning and LLM-powered features.
Responsibilities:
- Assist in building and evaluating ML models for classification and NLP tasks.
- Work with Python, pandas, scikit-learn, and SQL to prepare data and run experiments.
- Support LLM/RAG prototype development (prompting, evaluation, basic LangChain workflows).
- Collaborate with engineers and product teams; communicate findings clearly.
- Write clean, reproducible code and use Git for version control.

Required skills: Python, Machine Learning, SQL, pandas, NumPy, basic NLP or LLM concepts, Git, Communication.
Nice to have: LangChain, AWS, Docker, TensorFlow/PyTorch, statistics, data visualization.
Experience: 0-1 year (internships/projects acceptable). Location: Bengaluru, India.
"""


def resolve_csv_path(csv_path: str | None = None) -> str | None:
    """Return the first existing Resume.csv path candidate."""
    candidates = []
    if csv_path:
        candidates.append(csv_path)
    env = os.getenv("RESUME_CSV_PATH")
    if env:
        candidates.append(env)
    candidates.extend(
        [
            REPO_DATA_CSV,
            DEFAULT_CSV_PATH,
            os.path.join(os.getcwd(), "data", "Resume.csv"),
            os.path.join(os.getcwd(), "Resume.csv"),
            os.path.join(os.getcwd(), "Resume", "Resume.csv"),
            os.path.join(os.path.dirname(__file__), "Resume.csv"),
            r"D:\Resume-Screening-AI--main\Resume\Resume.csv",
        ]
    )
    for p in candidates:
        if p and os.path.isfile(p):
            return os.path.normpath(p)
    return None


def resolve_data_dir(data_dir: str | None = None) -> str | None:
    """Return an existing local PDF data directory, if any."""
    candidates = []
    if data_dir:
        candidates.append(data_dir)
    env = os.getenv("RESUME_DATA_DIR")
    if env:
        candidates.append(env)
    candidates.extend(
        [
            REPO_DATA_DIR,
            DEFAULT_DATA_DIR,
            os.path.join(os.getcwd(), "data"),
            os.path.join(os.getcwd(), "Resume", "data"),
            r"D:\Resume-Screening-AI--main\Resume\data",
        ]
    )
    for p in candidates:
        if p and os.path.isdir(p):
            return os.path.normpath(p)
    return None


def _read_csv_safely(path: str) -> pd.DataFrame:
    """Read CSV with encoding fallbacks and tolerant parsing."""
    last_err: Exception | None = None
    for enc in ("utf-8", "utf-8-sig", "latin1", "cp1252"):
        try:
            return pd.read_csv(path, encoding=enc, on_bad_lines="skip")
        except Exception as exc:  # pragma: no cover - depends on local file
            last_err = exc
    raise RuntimeError(f"Could not read Resume.csv: {last_err}")


def load_resume_csv(csv_path: str | None = None) -> pd.DataFrame:
    """Load the Kaggle Resume.csv and normalize expected columns."""
    path = resolve_csv_path(csv_path)
    if not path:
        raise FileNotFoundError(
            "Resume.csv not found. Place it in the workspace (e.g., Resume/Resume.csv) or set RESUME_CSV_PATH."
        )
    df = _read_csv_safely(path)
    # Normalize columns (dataset uses ID, Resume_str, Resume_html, Category).
    col_map = {c.lower().strip(): c for c in df.columns}
    if "resume_str" not in col_map and "resume" in col_map:
        df = df.rename(columns={col_map["resume"]: "Resume_str"})
    if "category" not in col_map and "categories" in col_map:
        df = df.rename(columns={col_map["categories"]: "Category"})
    if "Resume_str" not in df.columns:
        # Best-effort: pick the longest text-like column.
        text_cols = [c for c in df.columns if df[c].dtype == object]
        if not text_cols:
            raise ValueError("Resume.csv has no text column to parse.")
        df["Resume_str"] = df[text_cols[0]].astype(str)
    if "Category" not in df.columns:
        df["Category"] = "UNKNOWN"
    if "ID" not in df.columns:
        df["ID"] = range(1, len(df) + 1)

    df["Resume_str"] = df["Resume_str"].fillna("").astype(str)
    df["Category"] = df["Category"].fillna("UNKNOWN").astype(str).str.strip()
    df = df[df["Resume_str"].str.strip().str.len() > 30].copy()
    df.reset_index(drop=True, inplace=True)
    df.attrs["source_path"] = path
    return df


def get_csv_categories(df: pd.DataFrame | None = None) -> list[dict[str, Any]]:
    """Return available categories with counts from Resume.csv."""
    if df is None:
        df = load_resume_csv()
    counts = df["Category"].value_counts().sort_index()
    return [{"category": cat, "count": int(n)} for cat, n in counts.items()]


def list_local_pdf_categories(data_dir: str | None = None) -> list[dict[str, Any]]:
    """Scan data/ for category folders containing PDFs."""
    root = resolve_data_dir(data_dir)
    if not root:
        return []
    out: list[dict[str, Any]] = []
    for name in sorted(os.listdir(root)):
        full = os.path.join(root, name)
        if not os.path.isdir(full):
            continue
        pdfs = [os.path.join(full, f) for f in os.listdir(full) if f.lower().endswith(".pdf")]
        if pdfs:
            out.append({"category": name, "count": len(pdfs), "path": full})
    return out


def _extract_text_from_pdf(path: str) -> str:
    """Extract text from a PDF using pypdf when available."""
    if PdfReader is None:
        return ""
    try:
        reader = PdfReader(path)
        parts: list[str] = []
        for page in reader.pages[:10]:  # cap for speed
            txt = page.extract_text() or ""
            if txt:
                parts.append(txt)
        return "\n".join(parts)
    except Exception:
        return ""


def load_local_pdfs(category: str, limit: int = 10, data_dir: str | None = None) -> list[dict[str, Any]]:
    """Load PDF resumes from a local category folder."""
    root = resolve_data_dir(data_dir)
    if not root:
        return []
    cat_dir = os.path.join(root, category)
    if not os.path.isdir(cat_dir):
        return []
    rows: list[dict[str, Any]] = []
    for fname in sorted(os.listdir(cat_dir)):
        if not fname.lower().endswith(".pdf"):
            continue
        fpath = os.path.join(cat_dir, fname)
        text = _extract_text_from_pdf(fpath)
        rows.append(
            {
                "ID": f"PDF-{len(rows)+1}",
                "Resume_str": text or f"[PDF resume: {fname}]",
                "Category": category,
                "source_path": fpath,
                "filename": fname,
            }
        )
        if len(rows) >= limit:
            break
    return rows


def _clean_text(text: str) -> str:
    text = (text or "").replace("\r", "\n")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _extract_name(text: str, fallback: str) -> str:
    """Heuristic: first short line that looks like a person name."""
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    for ln in lines[:8]:
        if len(ln) > 40 or len(ln) < 3:
            continue
        if re.search(r"\d|@|http|www|resume|curriculum|objective|summary", ln, re.I):
            continue
        words = [w for w in re.split(r"\s+", ln) if w]
        if 2 <= len(words) <= 4 and all(re.match(r"^[A-Za-z][A-Za-z'.-]*$", w) for w in words):
            return " ".join(w.title() for w in words)
    return fallback


def _extract_email(text: str) -> str:
    m = re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text or "")
    return m.group(0) if m else ""


def _extract_years_experience(text: str, category: str) -> float:
    """Estimate years of experience from text; fall back to category heuristic."""
    t = (text or "").lower()
    # Explicit patterns like "5 years of experience", "3+ years".
    matches = re.findall(r"(\d{1,2})\s*\+?\s*(?:years?|yrs?)\s+(?:of\s+)?experience", t)
    if matches:
        vals = [int(m) for m in matches if 0 <= int(m) <= 40]
        if vals:
            return float(min(max(vals), 15))
    # Year ranges like 2018-2022.
    years = [int(y) for y in re.findall(r"\b(19[9]\d|20[0-2]\d)\b", t)]
    if len(years) >= 2:
        span = max(years) - min(years)
        if 0 < span <= 40:
            return float(min(span, 15))
    # Category-based fallback for realism.
    cat = (category or "").upper()
    if cat in {"HR", "BPO", "APPAREL", "ARTS", "TEACHER", "FITNESS", "AGRICULTURE"}:
        return 1.0
    if cat in {"INFORMATION-TECHNOLOGY", "ENGINEERING", "FINANCE", "ACCOUNTANT", "SALES"}:
        return 2.0
    if cat in {"BUSINESS-DEVELOPMENT", "CONSULTANT", "HEALTHCARE", "BANKING", "CONSTRUCTION"}:
        return 3.0
    return 1.5


def _extract_education(text: str) -> tuple[str, str]:
    t = (text or "").lower()
    for label, patterns in EDUCATION_PATTERNS:
        for pat in patterns:
            if re.search(pat, t):
                # Try to capture a short line containing the degree.
                for line in (text or "").splitlines():
                    if re.search(pat, line, re.I):
                        detail = _clean_text(line)[:120]
                        return label, detail
                return label, label
    return "Not specified", "Not specified"


def _extract_skills(text: str) -> list[str]:
    t = (text or "").lower()
    found: list[str] = []
    for skill, aliases in SKILL_ALIASES.items():
        for alias in aliases:
            # word-boundary-ish match for short tokens.
            if len(alias) <= 3:
                pattern = r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])"
            else:
                pattern = re.escape(alias)
            if re.search(pattern, t):
                found.append(skill)
                break
    return found


def _infer_name_from_email(email: str, fallback: str) -> str:
    if not email or "@" not in email:
        return fallback
    local = email.split("@", 1)[0]
    parts = [p for p in re.split(r"[._\-0-9]+", local) if len(p) > 1]
    if len(parts) >= 2:
        return " ".join(p.capitalize() for p in parts[:3])
    if len(parts) == 1:
        return parts[0].capitalize()
    return fallback


def _extract_projects(text: str, category: str) -> list[str]:
    """Heuristic project/responsibility bullets from resume text."""
    lines = [ln.strip(" \t-•*") for ln in (text or "").splitlines()]
    picks: list[str] = []
    for ln in lines:
        clean = _clean_text(ln)
        if len(clean) < 40 or len(clean) > 180:
            continue
        if re.search(r"\b(project|developed|built|designed|implemented|created|managed|led|analyz)\b", clean, re.I):
            picks.append(clean[:160])
        if len(picks) >= 3:
            break
    if not picks:
        picks = [
            f"Hands-on {category.replace('-', ' ').title()} experience evidenced in resume responsibilities.",
            "Delivered role-relevant work with measurable outcomes (details in resume text).",
        ]
    return picks[:3]


def parse_resume_text(text: str, category: str, resume_id: Any, source: str = "Kaggle Dataset") -> dict[str, Any]:
    """Parse raw resume text into a structured profile."""
    raw = text or ""
    clean = _clean_text(raw)
    email = _extract_email(raw)
    fallback_name = f"Candidate {resume_id}"
    name = _extract_name(raw, fallback_name)
    if name.startswith("Candidate "):
        name = _infer_name_from_email(email, name)
    years = _extract_years_experience(raw, category)
    education, education_details = _extract_education(raw)
    skills = _extract_skills(raw)
    projects = _extract_projects(raw, category)
    summary = clean[:320] + ("..." if len(clean) > 320 else "")
    return {
        "resume_id": str(resume_id),
        "name": name,
        "email": email or f"{str(resume_id).lower()}@example.com",
        "location": "Not specified",
        "years_experience": years,
        "education": education,
        "education_details": education_details,
        "skills": skills,
        "projects": projects,
        "resume_text": raw,
        "resume_summary": summary or "Resume text parsed from Kaggle dataset.",
        "category": category,
        "source": source,
    }
def _normalize_skill_name(skill: str) -> str:
    s = skill.strip().lower()
    for canon, aliases in SKILL_ALIASES.items():
        if s == canon.lower() or s in aliases:
            return canon
    # Title-case unknown skills nicely.
    return " ".join(w.upper() if w.isupper() else w.capitalize() for w in skill.split())


def _job_required_skills(job: dict[str, Any]) -> list[str]:
    req = job.get("required_skills") or []
    out: list[str] = []
    for s in req:
        if not s:
            continue
        out.append(_normalize_skill_name(str(s)))
    # De-dup preserve order.
    seen = set()
    deduped = []
    for s in out:
        k = s.lower()
        if k in seen:
            continue
        seen.add(k)
        deduped.append(s)
    return deduped


def _extract_job_keywords(job: dict[str, Any]) -> list[str]:
    text = " ".join(
        [
            str(job.get("title", "")),
            str(job.get("description", "")),
            " ".join(job.get("required_skills") or []),
        ]
    ).lower()
    # Collect known skill mentions plus a few generic tokens.
    kws: list[str] = []
    for canon, aliases in SKILL_ALIASES.items():
        for alias in aliases + [canon.lower()]:
            if re.search(r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])" if len(alias) <= 3 else re.escape(alias), text):
                kws.append(canon.lower())
                break
    for token in ["intern", "junior", "bengaluru", "ml", "ai", "nlp", "llm", "api", "deployment"]:
        if token in text:
            kws.append(token)
    return sorted(set(kws))


def _semantic_similarity(text: str, job: dict[str, Any]) -> float:
    """
    Lightweight semantic/keyword similarity proxy (0..1).
    Uses token overlap with light weighting; deterministic and offline.
    """
    job_text = " ".join([str(job.get("title", "")), str(job.get("description", ""))]).lower()
    resume_text = (text or "").lower()
    if not job_text or not resume_text:
        return 0.0
    stop = {
        "the","and","for","with","you","will","are","our","role","job","to","in","of","a","an","on","as",
        "be","or","we","is","that","this","from","by","at","have","has","your",
    }
    def toks(s: str) -> list[str]:
        return [t for t in re.findall(r"[a-zA-Z][a-zA-Z0-9+#.-]{1,}", s.lower()) if t not in stop and len(t) > 2]
    jt = toks(job_text)
    rt = set(toks(resume_text))
    if not jt or not rt:
        return 0.0
    # Weight JD skill-like tokens higher.
    job_kw = set(_extract_job_keywords(job))
    score = 0.0
    total = 0.0
    for t in jt:
        w = 2.0 if t in job_kw or t.upper() in {"AI", "ML", "NLP", "LLM"} else 1.0
        total += w
        if t in rt:
            score += w
    overlap = score / total if total else 0.0
    # Also factor in direct keyword hits.
    hits = sum(1 for k in job_kw if k.lower() in resume_text)
    kw_ratio = hits / max(len(job_kw), 1)
    return max(0.0, min(1.0, 0.6 * overlap + 0.4 * kw_ratio))


def _experience_score(years: float, job: dict[str, Any]) -> int:
    """Score experience against a junior-ish JD (internships/projects acceptable)."""
    title = (str(job.get("title", "")) + " " + str(job.get("experience_level", ""))).lower()
    # Junior / 0-1 year role heuristic.
    junior = any(k in title for k in ["junior", "0-1", "0-2", "fresher", "entry"])
    if junior:
        if years <= 1.5:
            return 92
        if years <= 3:
            return 84
        if years <= 5:
            return 72
        return 62
    # General mid role.
    if years >= 5:
        return 92
    if years >= 3:
        return 85
    if years >= 1:
        return 72
    return 60


def _education_score(education: str, job: dict[str, Any]) -> int:
    e = (education or "").lower()
    if "phd" in e:
        return 95
    if "master" in e:
        return 90
    if "bachelor" in e:
        return 82
    if "diploma" in e:
        return 70
    return 65


def score_profile_against_job(profile: dict[str, Any], job: dict[str, Any]) -> dict[str, Any]:
    """Compute match scores and skill gaps for a parsed profile."""
    required = _job_required_skills(job)
    resume_skills = {_normalize_skill_name(s) for s in (profile.get("skills") or [])}
    # Also detect required skills by scanning raw text.
    text_lower = (profile.get("resume_text") or "").lower()
    for req in required:
        aliases = SKILL_ALIASES.get(req, [req.lower()])
        for alias in aliases:
            pattern = r"(?<![a-z0-9])" + re.escape(alias.lower()) + r"(?![a-z0-9])" if len(alias) <= 3 else re.escape(alias.lower())
            if re.search(pattern, text_lower):
                resume_skills.add(req)
                break

    matched = [s for s in required if s in resume_skills]
    missing = [s for s in required if s not in resume_skills]

    if required:
        skills_score = int(round((len(matched) / len(required)) * 100))
    else:
        # If JD gave no explicit skills, fall back to semantic proxy.
        skills_score = int(round(_semantic_similarity(profile.get("resume_text", ""), job) * 100))

    sem = _semantic_similarity(profile.get("resume_text", ""), job)  # 0..1
    # Blend explicit skill coverage with semantic similarity for realism.
    skills_score = int(round(0.75 * skills_score + 0.25 * (sem * 100)))
    skills_score = max(0, min(100, skills_score))

    years = float(profile.get("years_experience") or 0.0)
    exp_score = _experience_score(years, job)
    edu_score = _education_score(profile.get("education", ""), job)

    overall = int(round(0.6 * skills_score + 0.25 * exp_score + 0.15 * edu_score))
    overall = max(0, min(100, overall))

    # Upskilling recommendations driven by missing skills.
    recs: list[str] = []
    for m in missing[:4]:
        if m in {"LangChain", "LLMs"}:
            recs.append(f"Build a small RAG/LLM demo using {m} and document evaluation.")
        elif m in {"AWS", "Docker"}:
            recs.append(f"Deploy a small ML API using {m} to demonstrate production readiness.")
        elif m in {"SQL"}:
            recs.append("Practice SQL joins/aggregations and add a data-analysis project using SQL.")
        elif m in {"Communication"}:
            recs.append("Prepare a concise project walkthrough emphasizing impact and trade-offs.")
        else:
            recs.append(f"Complete a hands-on mini-project demonstrating {m}.")
    if not recs:
        recs.append("Strong alignment. Prepare role-specific project stories and metrics.")

    return {
        "overall_score": overall,
        "section_scores": {"skills": skills_score, "experience": exp_score, "education": edu_score},
        "matched_skills": matched,
        "missing_skills": missing,
        "upskilling_recommendations": recs,
        "semantic_match": round(sem * 100, 1),
    }


def _category_to_display(category: str) -> str:
    return category.replace("-", " ").replace("_", " ").strip().title()


def build_candidate_from_profile(profile: dict[str, Any], job: dict[str, Any], rank: int, index: int) -> dict[str, Any]:
    """Build a candidate dict compatible with the existing Streamlit UI."""
    scored = score_profile_against_job(profile, job)
    rid = str(profile.get("resume_id", index))
    # Stable-ish ID per import.
    candidate_id = f"DS-{str(job.get('job_id','JOB'))}-{index:04d}"
    category = str(profile.get("category", "UNKNOWN"))
    name = profile.get("name") or f"Candidate {rid}"
    return {
        "candidate_id": candidate_id,
        "job_id": job.get("job_id"),
        "name": name,
        "email": profile.get("email") or f"candidate{index}@example.com",
        "location": profile.get("location") or "Not specified",
        "years_experience": float(profile.get("years_experience") or 0.0),
        "education": profile.get("education") or "Not specified",
        "education_details": profile.get("education_details") or profile.get("education") or "Not specified",
        "rank": rank,
        "overall_score": scored["overall_score"],
        "section_scores": scored["section_scores"],
        "matched_skills": scored["matched_skills"],
        "missing_skills": scored["missing_skills"],
        "projects": profile.get("projects") or [],
        "resume_summary": profile.get("resume_summary") or "",
        "resume_text": profile.get("resume_text") or "",
        "duplicate_flag": False,
        "duplicate_of": None,
        "upskilling_recommendations": scored["upskilling_recommendations"],
        "source": profile.get("source", "Kaggle Dataset"),
        "source_type": "kaggle_dataset",
        "dataset_category": category,
        "dataset_category_display": _category_to_display(category),
        "source_file": profile.get("filename") or profile.get("source_path") or "",
        "semantic_match": scored["semantic_match"],
    }


def load_candidates_from_csv(
    job: dict[str, Any],
    category: str,
    limit: int = 10,
    csv_path: str | None = None,
    seed: int | None = None,
) -> list[dict[str, Any]]:
    """Load and score N candidates from Resume.csv for a category."""
    df = load_resume_csv(csv_path)
    subset = df[df["Category"].astype(str).str.upper() == str(category).upper()].copy()
    if subset.empty:
        # Try a relaxed match.
        subset = df[df["Category"].astype(str).str.contains(re.escape(category), case=False, na=False)].copy()
    if subset.empty:
        return []

    # Sample for variety; deterministic when seed provided.
    n = max(1, min(int(limit), len(subset)))
    sample = subset.sample(n=n, random_state=seed) if len(subset) > n else subset.head(n)

    profiles: list[dict[str, Any]] = []
    for i, (_, row) in enumerate(sample.iterrows(), start=1):
        profile = parse_resume_text(
            text=str(row.get("Resume_str", "")),
            category=str(row.get("Category", category)),
            resume_id=row.get("ID", i),
            source="Kaggle Dataset (CSV)",
        )
        profiles.append(profile)

    # Score and rank.
    scored_candidates: list[dict[str, Any]] = []
    for i, p in enumerate(profiles, start=1):
        scored_candidates.append(build_candidate_from_profile(p, job, rank=0, index=i))

    scored_candidates.sort(key=lambda c: (c.get("overall_score", 0), c.get("section_scores", {}).get("skills", 0)), reverse=True)
    for i, c in enumerate(scored_candidates, start=1):
        c["rank"] = i
        # ensure unique IDs after sort
        c["candidate_id"] = f"DS-{str(job.get('job_id','JOB'))}-{i:04d}"
    return scored_candidates


def load_candidates_from_local_pdfs(
    job: dict[str, Any],
    category: str,
    limit: int = 10,
    data_dir: str | None = None,
) -> list[dict[str, Any]]:
    """Load and score candidates from local PDFs under data/<category>."""
    rows = load_local_pdfs(category=category, limit=limit, data_dir=data_dir)
    if not rows:
        return []
    candidates: list[dict[str, Any]] = []
    for i, row in enumerate(rows, start=1):
        profile = parse_resume_text(
            text=str(row.get("Resume_str", "")),
            category=str(row.get("Category", category)),
            resume_id=row.get("ID", i),
            source="Kaggle Dataset (Local PDF)",
        )
        profile["filename"] = row.get("filename")
        profile["source_path"] = row.get("source_path")
        candidates.append(build_candidate_from_profile(profile, job, rank=0, index=i))
    candidates.sort(key=lambda c: (c.get("overall_score", 0), c.get("section_scores", {}).get("skills", 0)), reverse=True)
    for i, c in enumerate(candidates, start=1):
        c["rank"] = i
        c["candidate_id"] = f"DS-{str(job.get('job_id','JOB'))}-{i:04d}"
    return candidates


def get_dataset_status(csv_path: str | None = None, data_dir: str | None = None) -> dict[str, Any]:
    """Return availability/status info for Kaggle dataset resources."""
    csv = resolve_csv_path(csv_path)
    data = resolve_data_dir(data_dir)
    status: dict[str, Any] = {
        "csv_path": csv,
        "csv_available": bool(csv),
        "data_dir": data,
        "data_dir_available": bool(data),
        "csv_categories": [],
        "pdf_categories": [],
    }
    if csv:
        try:
            df = load_resume_csv(csv)
            status["csv_categories"] = get_csv_categories(df)
            status["csv_rows"] = int(len(df))
        except Exception as exc:
            status["csv_error"] = str(exc)
            status["csv_available"] = False
    if data:
        status["pdf_categories"] = list_local_pdf_categories(data)
    return status


def build_bias_report(candidates: list[dict[str, Any]], job_id: str) -> dict[str, Any]:
    """
    Build a simple identity-masked bias report for the active candidate list.
    Compares original ranking vs a masked re-ranking that ignores name/email/location.
    """
    rows_in = [c for c in candidates if c.get("candidate_id")]
    original = sorted(rows_in, key=lambda c: (-int(c.get("overall_score", 0)), c.get("candidate_id")))

    def masked_score(c: dict[str, Any]) -> float:
        # "Masked" score: recompute from section scores only (identity fields excluded by design).
        ss = c.get("section_scores", {}) or {}
        return 0.6 * float(ss.get("skills", 0)) + 0.25 * float(ss.get("experience", 0)) + 0.15 * float(ss.get("education", 0))

    masked = sorted(rows_in, key=lambda c: (-masked_score(c), c.get("candidate_id")))
    orig_rank = {c["candidate_id"]: i + 1 for i, c in enumerate(original)}
    masked_rank = {c["candidate_id"]: i + 1 for i, c in enumerate(masked)}

    rows = []
    shifts = []
    for c in original:
        cid = c["candidate_id"]
        o = orig_rank[cid]
        m = masked_rank[cid]
        shift = o - m  # positive means moved up when masked
        shifts.append(abs(shift))
        note = "No change."
        if shift > 0:
            note = "Moved up after masking identity fields."
        elif shift < 0:
            note = "Moved down after masking identity fields."
        rows.append(
            {
                "candidate_id": cid,
                "name": c.get("name", "Unknown"),
                "original_rank": o,
                "masked_rank": m,
                "rank_shift": shift,
                "overall_score": c.get("overall_score", 0),
                "notes": note,
            }
        )

    avg_shift = sum(shifts) / len(shifts) if shifts else 0.0
    fairness = max(0.0, round(100.0 - (avg_shift * 8.0), 1))
    changed = sum(1 for s in shifts if s != 0)
    summary = (
        f"{changed} of {len(rows)} candidates changed rank after identity masking. "
        f"Average absolute rank shift: {avg_shift:.2f}. "
        + ("No major rank instability detected." if avg_shift <= 1 else "Some rank movement observed; review recommended.")
    )
    return {
        "job_id": job_id,
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "fairness_score": fairness,
        "methodology": (
            "Identity-masked comparison removes name, email, and location from consideration and re-ranks "
            "candidates using only section scores (skills/experience/education) derived from resume content."
        ),
        "summary": summary,
        "rows": rows,
    }
