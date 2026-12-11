
"""HireSight AI — Industry-grade Streamlit recruitment intelligence dashboard.

Frontend only. Talks to the existing FastAPI backend through POST /api/analyze
and GET /api/health. No LangFlow dependency is used by this UI.
"""

import json
import os
from html import escape
import time
from dataclasses import dataclass
from pathlib import Path

import altair as alt
import pandas as pd
import requests
import streamlit as st


# ============================================================
# APP CONFIG
# ============================================================
API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
SAMPLES = Path(__file__).resolve().parent.parent / "evaluation" / "samples"

st.set_page_config(
    page_title="HireSight AI · Talent Intelligence",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.session_state.setdefault("result", None)
st.session_state.setdefault("pins", set())
st.session_state.setdefault("spotlight", None)
st.session_state.setdefault("took", None)
st.session_state.setdefault("demo", False)
st.session_state.setdefault("show_shortlist_history", False)
st.session_state.setdefault("selected_shortlist_entry", None)


# ============================================================
# DESIGN SYSTEM
# ============================================================
THEME_CSS = Path(__file__).with_name('theme.css').read_text(encoding='utf-8')
st.markdown(f'<style>{THEME_CSS}</style>', unsafe_allow_html=True)


# ============================================================
# DATA / UI HELPERS
# ============================================================
COLORS = ["#8B2E2B", "#3F6B5C", "#C46A3A", "#D4B483"]
PARTS = (
    ("semantic", "Semantic fit"),
    ("required_skills", "Required skills"),
    ("preferred_skills", "Preferred skills"),
    ("experience", "Experience"),
)
DEFAULT_WEIGHTS = {
    "semantic": 0.50,
    "required_skills": 0.30,
    "preferred_skills": 0.10,
    "experience": 0.10,
}
SCORE_COLS = ("Final", "Semantic", "Required", "Preferred", "Experience")


@dataclass
class Sample:
    name: str
    data: bytes
    type: str = "text/plain"

    def getvalue(self) -> bytes:
        return self.data


def cname(c: dict) -> str:
    return c.get("name") or c.get("filename") or "Unknown candidate"


def clabel(c: dict) -> str:
    return f"#{c.get('rank', '?')} {cname(c)}"


def cid(c: dict) -> str:
    return c.get("file_hash") or c.get("filename") or cname(c)


def sk(c: dict, key: str) -> list[str]:
    return (c.get("skills") or {}).get(key) or []


def initials(name: str) -> str:
    parts = [x for x in str(name).split() if x]
    return "".join(x[0] for x in parts[:2]).upper() or "C"


def status_of(final: float, threshold: float) -> str:
    return "Shortlisted" if final >= threshold else "Below threshold"


def status_style(final: float, threshold: float) -> tuple[str, str]:
    if final >= threshold:
        return "SHORTLISTED", "#E8F3EE", "#2F5648"
    if final >= 55:
        return "POTENTIAL", "#F8EFE4", "#9A4D28"
    return "LOW MATCH", "#F6E8E4", "#8B2E2B"


def badges(items: list[str], kind: str) -> str:
    cls = {
        "green": "chip-green",
        "red": "chip-red",
        "blue": "chip-blue",
        "purple": "chip-purple",
    }.get(kind, "chip-blue")
    if not items:
        return '<span style="color:var(--muted2);font-size:.68rem">None detected</span>'
    return "".join(
        f'<span class="chip {cls}">{escape(str(s))}</span>'
        for s in items
    )


def ring_html(value: float) -> str:
    pct = max(0.0, min(100.0, float(value)))
    return f'<div class="ring" style="--p:{pct:.1f}"><span>{pct:.0f}</span></div>'


def score_bar(scores: dict, weights: dict) -> str:
    parts = []
    for (key, _), color in zip(PARTS, COLORS):
        value = max(0.0, float(scores.get(key, 0)) * float(weights.get(key, 0)))
        parts.append(
            f'<span style="width:{value:.2f}%;background:{color}" '
            f'title="{key}: {value:.1f} weighted points"></span>'
        )
    return '<div class="scorebar">' + "".join(parts) + "</div>"


def legend_html(weights: dict) -> str:
    return (
        '<div class="legend">'
        + "".join(
            f'<i style="background:{color}"></i>{label} {weights.get(key, 0):.0%}'
            for (key, label), color in zip(PARTS, COLORS)
        )
        + "</div>"
    )


def to_dataframe(cands: list[dict], threshold: float) -> pd.DataFrame:
    rows = []
    for c in cands:
        s = c.get("scores") or {}
        req = len(sk(c, "matched_required"))
        missing = len(sk(c, "missing_required"))
        rows.append(
            {
                "Rank": c.get("rank"),
                "Candidate": cname(c),
                "Status": status_of(float(s.get("final", 0)), threshold),
                "Final": float(s.get("final", 0)),
                "Semantic": float(s.get("semantic", 0)),
                "Required": float(s.get("required_skills", 0)),
                "Preferred": float(s.get("preferred_skills", 0)),
                "Experience": float(s.get("experience", 0)),
                "Required met": f"{req}/{req + missing}",
            }
        )
    return pd.DataFrame(rows)


def export_csv(cands: list[dict]) -> bytes:
    rows = []
    for c in cands:
        s = c.get("scores") or {}
        rows.append(
            {
                "Rank": c.get("rank"),
                "Candidate": cname(c),
                "Final Score": s.get("final", 0),
                "Semantic Score": s.get("semantic", 0),
                "Required Skill Score": s.get("required_skills", 0),
                "Preferred Skill Score": s.get("preferred_skills", 0),
                "Experience Score": s.get("experience", 0),
                "Matched Skills": "; ".join(
                    sk(c, "matched_required") + sk(c, "matched_preferred")
                ),
                "Missing Skills": "; ".join(
                    sk(c, "missing_required") + sk(c, "missing_preferred")
                ),
            }
        )
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")


def candidate_report(candidate: dict, job: dict, threshold: float) -> str:
    """Create a concise, evidence-based downloadable report for one candidate."""
    s = candidate.get("scores") or {}
    education = candidate.get("education") or []
    experience = candidate.get("experience") or []
    projects = candidate.get("projects") or []
    required_matched = sk(candidate, "matched_required")
    required_missing = sk(candidate, "missing_required")
    preferred_matched = sk(candidate, "matched_preferred")
    preferred_missing = sk(candidate, "missing_preferred")

    lines = [
        "HIRESIGHT AI — CANDIDATE EVALUATION REPORT",
        "=" * 52,
        f"Candidate: {cname(candidate)}",
        f"Role: {job.get('title') or 'Not specified'}",
        f"Resume: {candidate.get('filename') or 'Not specified'}",
        f"Rank: #{candidate.get('rank', '?')}",
        f"Status: {status_of(float(s.get('final', 0)), threshold)}",
        "",
        "SCORE SUMMARY",
        "-" * 52,
        f"Final score:       {float(s.get('final', 0)):.1f}/100",
        f"Semantic fit:      {float(s.get('semantic', 0)):.1f}/100",
        f"Required skills:   {float(s.get('required_skills', 0)):.1f}/100",
        f"Preferred skills:  {float(s.get('preferred_skills', 0)):.1f}/100",
        f"Experience:        {float(s.get('experience', 0)):.1f}/100",
        f"Shortlist threshold: {threshold}/100",
        "",
        "CONTACT",
        "-" * 52,
        f"Email: {candidate.get('email') or 'Not detected'}",
        f"Phone: {candidate.get('phone') or 'Not detected'}",
        f"LinkedIn: {candidate.get('linkedin') or 'Not detected'}",
        f"GitHub: {candidate.get('github') or 'Not detected'}",
        f"Portfolio: {candidate.get('portfolio') or 'Not detected'}",
        "",
        "REQUIRED SKILLS",
        "-" * 52,
        f"Matched: {', '.join(map(str, required_matched)) or 'None detected'}",
        f"Missing: {', '.join(map(str, required_missing)) or 'None detected'}",
        "",
        "PREFERRED SKILLS",
        "-" * 52,
        f"Matched: {', '.join(map(str, preferred_matched)) or 'None detected'}",
        f"Missing: {', '.join(map(str, preferred_missing)) or 'None detected'}",
        "",
        "AI RECRUITER BRIEF",
        "-" * 52,
        str(candidate.get("summary") or "No summary available."),
        "",
        "EDUCATION",
        "-" * 52,
    ]

    if education:
        for item in education:
            details = " · ".join(str(x) for x in [
                item.get("degree"), item.get("field"), item.get("institution"), item.get("graduation_year")
            ] if x)
            lines.append(details or "Education details detected but not specified.")
    else:
        lines.append("No education details detected.")

    lines += ["", "EXPERIENCE", "-" * 52]
    if experience:
        for item in experience:
            role = item.get("job_title") or "Role not stated"
            company = item.get("company") or "Company not stated"
            dates = f"{item.get('start_date') or '?'} → {item.get('end_date') or 'Present'}"
            lines.append(f"{role} — {company} ({dates})")
    else:
        lines.append("No experience details detected.")

    lines += ["", "PROJECTS", "-" * 52]
    if projects:
        for item in projects:
            name = item.get("name") or "Project"
            tech = item.get("technologies") or []
            lines.append(f"{name}" + (f" — {', '.join(map(str, tech))}" if tech else ""))
    else:
        lines.append("No project details detected.")

    questions = candidate.get("interview_questions") or {}
    if any(questions.get(key) for key, _ in INTERVIEW_SECTIONS):
        lines += ["", "INTERVIEW QUESTIONS", "-" * 52]
        for key, label in INTERVIEW_SECTIONS:
            items = questions.get(key) or []
            if items:
                lines.append(f"{label}:")
                lines += [f"  {i}. {q}" for i, q in enumerate(items, 1)]

    lines += [
        "",
        "DISCLAIMER",
        "-" * 52,
        "Scores and ranking are computed deterministically from the configured evaluation criteria.",
        "The AI-generated brief is grounded in extracted resume evidence and does not change the score or rank.",
    ]
    return "\n".join(lines)


# ============================================================
# INTEGRATION VIEWS (OCR + INTERVIEW QUESTIONS)
# ============================================================
INTERVIEW_SECTIONS = [
    ("technical", "Technical"),
    ("hr_behavioral", "HR & behavioral"),
    ("project_experience", "Projects & experience"),
    ("skill_gap", "Skill gaps"),
]


def render_input_source(candidate: dict) -> None:
    """Show a note when the resume text came from OCR or could not be read."""
    source = str(candidate.get("input_source") or "text")
    ocr = candidate.get("ocr") or {}
    if candidate.get("parse_error"):
        st.warning(f"Resume could not be fully read: {candidate['parse_error']}")
    elif source.startswith("ocr"):
        conf = ocr.get("confidence")
        conf_text = f"{float(conf):.0f}% mean confidence" if conf is not None else "confidence unknown"
        st.info(
            f"Text extracted with OCR ({ocr.get('engine') or 'ocr'}, {ocr.get('pages') or 1} page(s), {conf_text}). "
            "Check names and skills against the original file."
        )


def render_interview_questions(candidate: dict) -> None:
    questions = candidate.get("interview_questions") or {}
    if not any(questions.get(key) for key, _ in INTERVIEW_SECTIONS):
        return
    source = questions.get("source") or "template"
    source_label = "local LLM" if source == "ollama" else ("template" if source == "template" else source)
    st.markdown(
        f"""
        <div class="section-title">
          <h3>Interview questions</h3>
          <span>Personalised from skills, projects and gaps · {escape(source_label)}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    tabs = st.tabs([f"{label} ({len(questions.get(key) or [])})" for key, label in INTERVIEW_SECTIONS])
    for tab, (key, _) in zip(tabs, INTERVIEW_SECTIONS):
        with tab:
            items = questions.get(key) or []
            if items:
                st.markdown("\n".join(f"{i}. {q}" for i, q in enumerate(items, 1)))
            else:
                st.caption("No questions in this category.")


# ============================================================
# API
# ============================================================
def api_error(resp: requests.Response) -> str:
    try:
        return str(resp.json().get("detail", resp.text))
    except (ValueError, AttributeError):
        return resp.text[:400]


def analyze(title: str, jd: str, files) -> dict | None:
    try:
        response = requests.post(
            f"{API_URL}/api/analyze",
            data={"job_title": title, "job_description": jd},
            files=[
                (
                    "resumes",
                    (
                        f.name,
                        f.getvalue(),
                        f.type or "application/octet-stream",
                    ),
                )
                for f in files
            ],
            timeout=1800,
        )
    except requests.ConnectionError:
        st.error(f"FastAPI is not reachable at `{API_URL}`. Start the backend and retry.")
        return None
    except requests.Timeout:
        st.error("The analysis timed out. Try a smaller candidate batch.")
        return None
    except requests.RequestException as exc:
        st.error(f"API request failed: {exc}")
        return None

    if response.status_code != 200:
        st.error(api_error(response))
        return None

    try:
        return response.json()
    except ValueError:
        st.error("The API returned an invalid JSON response.")
        return None


@st.cache_data(ttl=10, show_spinner=False)
def system_status() -> dict | None:
    try:
        response = requests.get(f"{API_URL}/api/health", timeout=3)
        if response.ok:
            return response.json()
    except requests.RequestException:
        pass
    return None


@st.dialog("Shortlisted candidate", width="large")
def show_shortlisted_candidate(entry: dict) -> None:
    candidate = entry.get("candidate") or {}
    name = entry.get("candidate_name") or cname(candidate)
    role = entry.get("job_title") or "Role not specified"
    score = float(entry.get("final_score") or (candidate.get("scores") or {}).get("final", 0))
    rank = entry.get("rank") or candidate.get("rank") or "?"
    email = str(candidate.get("email") or "").strip()
    phone = candidate.get("phone") or "Not detected"
    linkedin = candidate.get("linkedin") or "Not detected"
    github = candidate.get("github") or "Not detected"
    portfolio = candidate.get("portfolio") or "Not detected"

    st.markdown(f"### {name}")
    st.caption(f"Rank #{rank} · {role} · Shortlisted {str(entry.get('shortlisted_at') or '').replace('T', ' ')[:19]}")

    c1, c2, c3 = st.columns(3)
    c1.metric("Final score", f"{score:.1f}/100")
    c2.metric("Required skills", f"{float((candidate.get('scores') or {}).get('required_skills', 0)):.1f}")
    c3.metric("Experience", f"{float((candidate.get('scores') or {}).get('experience', 0)):.1f}")

    st.markdown("#### Contact")
    st.write(f"**Email:** {email or 'Not detected'}")
    st.write(f"**Phone:** {phone}")
    st.write(f"**LinkedIn:** {linkedin}")
    st.write(f"**GitHub:** {github}")
    st.write(f"**Portfolio:** {portfolio}")

    if email:
        st.link_button("✉️ Email candidate", f"mailto:{email}", width="stretch")
    else:
        st.button("✉️ Email candidate", disabled=True, width="stretch", help="No email address was detected in this resume.")

    left, right = st.columns(2)
    with left:
        st.markdown("#### Matched required skills")
        st.write(", ".join(sk(candidate, "matched_required")) or "None detected")
        st.markdown("#### Education")
        education = candidate.get("education") or []
        if education:
            for item in education:
                details = " · ".join(str(x) for x in [item.get("degree"), item.get("field"), item.get("institution"), item.get("graduation_year")] if x)
                st.write(details or "Education details detected.")
        else:
            st.write("No education details detected.")

    with right:
        st.markdown("#### Missing required skills")
        st.write(", ".join(sk(candidate, "missing_required")) or "None detected")
        st.markdown("#### Experience")
        experience = candidate.get("experience") or []
        if experience:
            for item in experience:
                details = " · ".join(str(x) for x in [item.get("role"), item.get("company"), item.get("duration")] if x)
                st.write(details or str(item))
        else:
            st.write("No experience details detected.")

    st.markdown("#### AI recruiter brief")
    st.write(candidate.get("summary") or "No summary available.")
    render_interview_questions(candidate)

    report_text = entry.get("report") or candidate_report(candidate, {"title": role}, 0)
    slug = "_".join(str(name).split()) or "candidate"
    st.download_button(
        "Download candidate report",
        report_text,
        f"candidate_report_{slug}.txt",
        "text/plain",
        width="stretch",
        icon=":material/download:",
    )


def get_shortlist_entries() -> list[dict]:
    try:
        response = requests.get(f"{API_URL}/api/shortlist", timeout=5)
        if response.ok:
            data = response.json()
            return data if isinstance(data, list) else []
    except requests.RequestException:
        pass
    return []


def add_shortlist_entry(candidate: dict, job_title: str, report: str) -> bool:
    payload = {
        "candidate_id": cid(candidate),
        "candidate": candidate,
        "job_title": job_title or "Role not specified",
        "report": report,
    }
    try:
        response = requests.post(
            f"{API_URL}/api/shortlist",
            json=payload,
            timeout=10,
        )
        if response.ok:
            return True
        st.error(api_error(response))
    except requests.RequestException as exc:
        st.error(f"Could not save shortlist entry: {exc}")
    return False


def delete_shortlist_entry(entry_id: int) -> bool:
    try:
        response = requests.delete(
            f"{API_URL}/api/shortlist/{entry_id}",
            timeout=10,
        )
        if response.ok:
            return True
        st.error(api_error(response))
    except requests.RequestException as exc:
        st.error(f"Could not delete shortlist entry: {exc}")
    return False


def run_screening(title: str, jd: str, files) -> None:
    with st.status(
        f"Analyzing {len(files)} candidate resume(s)…",
        expanded=True,
    ) as box:
        st.write("Parsing resumes and extracting candidate information.")
        st.write("Generating BGE-M3 embeddings, evaluating skills and computing deterministic scores.")
        t0 = time.time()
        result = analyze(title, jd, files)
        elapsed = time.time() - t0

        if result:
            st.session_state.result = result
            st.session_state.took = elapsed
            st.session_state.pins = set()
            st.session_state.spotlight = None
            box.update(
                label=f"✓ Screening complete · {len(files)} resumes · {elapsed:.1f}s",
                state="complete",
                expanded=False,
            )
        else:
            box.update(
                label="Screening failed",
                state="error",
                expanded=True,
            )


# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown(
        """
        <div class="side-brand">
          <div class="side-logo">H</div>
          <div>
            <div class="side-name">HireSight</div>
            <div class="side-sub">Private talent atelier</div>
          </div>
        </div>
        <div class="side-status">
          <span class="online-dot"></span>
          Local workspace · resumes never leave this machine
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="side-section">01 · Define the hiring brief</div>',
        unsafe_allow_html=True,
    )

    with st.form("setup", border=False):
        job_title = st.text_input(
            "Job title",
            placeholder="e.g. AI/ML Engineer",
        )
        jd_text = st.text_area(
            "Job description",
            height=205,
            placeholder=(
                "Paste the complete job description.\n\n"
                "Include required skills, preferred skills, responsibilities, "
                "experience and education."
            ),
        )

        st.markdown(
            '<div class="side-section">02 · Add candidate pool</div>',
            unsafe_allow_html=True,
        )
        uploads = st.file_uploader(
            "Resumes",
            type=["pdf", "txt", "png", "jpg", "jpeg", "tif", "tiff", "bmp", "webp"],
            accept_multiple_files=True,
            help=(
                "Upload PDF, TXT or scanned/image resumes (PNG, JPG, TIFF). "
                "Scanned files are read with OCR. Multiple resumes can be screened together."
            ),
        )

        run = st.form_submit_button(
            "Screen this hiring round",
            type="primary",
            width="stretch",
            icon=":material/play_arrow:",
        )

    if uploads:
        st.markdown(
            f'<div class="side-status">📄 <b>{len(uploads)}</b>&nbsp; candidate resume(s) ready</div>',
            unsafe_allow_html=True,
        )

    if SAMPLES.exists():
        if st.button(
            "Run guided demo",
            width="stretch",
            icon=":material/science:",
            help="Runs the bundled evaluation job and sample resumes.",
        ):
            st.session_state.demo = True
            st.rerun()

    st.markdown(
        '<div class="side-section">03 · Decision threshold</div>',
        unsafe_allow_html=True,
    )
    threshold = st.slider(
        "Shortlist threshold",
        0,
        100,
        60,
        help="Candidates at or above this score are considered shortlisted.",
    )

    if st.session_state.result:
        if st.button(
            "Clear screening",
            width="stretch",
            icon=":material/delete_sweep:",
        ):
            st.session_state.result = None
            st.session_state.pins = set()
            st.session_state.spotlight = None
            st.session_state.took = None
            st.rerun()

    # Persistent shortlist history backed by the same SQLite database as FastAPI.
    history_entries = get_shortlist_entries()
    st.divider()
    st.markdown(
        '<div class="side-section">04 · Persistent shortlist</div>',
        unsafe_allow_html=True,
    )
    if st.button(
        f"⭐ Shortlisted history ({len(history_entries)})",
        width="stretch",
        icon=":material/star:",
        help="View candidates saved permanently in SQLite.",
    ):
        st.session_state.show_shortlist_history = not st.session_state.show_shortlist_history
        st.rerun()

    if st.session_state.show_shortlist_history:
        if not history_entries:
            st.caption("No candidates have been shortlisted yet.")
        else:
            st.caption("Click a candidate to open the full profile and email option.")
            for entry in history_entries[:10]:
                score = float(entry.get("final_score") or 0)
                candidate_name = entry.get("candidate_name") or "Candidate"
                if st.button(
                    f"#{entry.get('rank') or '?'} {candidate_name} · {score:.1f}/100",
                    key=f"open_shortlist_{entry.get('id')}",
                    width="stretch",
                    icon=":material/person:",
                ):
                    st.session_state.selected_shortlist_entry = entry
                    show_shortlisted_candidate(entry)
                st.caption(
                    f"{entry.get('job_title') or 'Role'} · "
                    f"{str(entry.get('shortlisted_at') or '').replace('T', ' ')[:19]}"
                )
                if st.button(
                    "🗑 Remove",
                    key=f"delete_shortlist_{entry.get('id')}",
                    width="stretch",
                    icon=":material/delete:",
                ):
                    if delete_shortlist_entry(int(entry["id"])):
                        st.rerun()
                st.divider()

    st.markdown(
        '<div class="side-section">System status</div>',
        unsafe_allow_html=True,
    )
    health = system_status()

    if health is None:
        st.markdown(
            '<div class="side-status">API offline · start FastAPI on port 8000</div>',
            unsafe_allow_html=True,
        )
    else:
        graph_name = health.get("graph", "LangGraph")
        ollama = health.get("ollama", "unknown")
        st.markdown(
            f'<div class="side-status"><span class="online-dot"></span>'
            f"FastAPI live · {escape(str(graph_name))} · Ollama {escape(str(ollama))}</div>",
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div class="side-help">
        Scoring is deterministic. The language model is used only for grounded
        candidate summaries and recruitment reporting.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# INPUT / RUN
# ============================================================
if st.session_state.demo:
    st.session_state.demo = False
    jd_file = SAMPLES / "job_description.txt"
    resume_dir = SAMPLES / "resumes"

    if jd_file.exists() and resume_dir.exists():
        demo_files = [
            Sample(p.name, p.read_bytes())
            for p in sorted(resume_dir.glob("*.txt"))
        ]
        jd = jd_file.read_text(encoding="utf-8")
        title = jd.splitlines()[0].strip() or "AI/ML Engineer"
        run_screening(title, jd, demo_files)
    else:
        st.error("Demo files were not found in evaluation/samples.")

elif run:
    if not job_title.strip():
        st.warning("Enter a job title before starting the analysis.")
    elif not jd_text.strip():
        st.warning("Enter a job description before starting the analysis.")
    elif not uploads:
        st.warning("Upload at least one PDF or TXT resume.")
    else:
        run_screening(job_title.strip(), jd_text.strip(), uploads)


# ============================================================
# EMPTY STATE
# ============================================================
result = st.session_state.result

if not result:
    st.markdown(
        """
        <div class="hero">
          <div class="hero-kicker">Private talent intelligence</div>
          <h1>Read the room. Rank the talent. Decide with evidence.</h1>
          <p>
            HireSight turns a stack of resumes into a scored, explainable shortlist —
            semantic fit, required skills, preferred skills and experience, all on
            this machine. No cloud. No guesswork. A hiring brief you can defend.
          </p>
          <div class="hero-badges">
            <span class="hero-badge">BGE-M3 meaning match</span>
            <span class="hero-badge">Deterministic scoring</span>
            <span class="hero-badge">Local Ollama briefs</span>
            <span class="hero-badge">Persistent shortlist</span>
            <span class="hero-badge">Side-by-side compare</span>
          </div>
        </div>
        <div class="empty">
          <div>
            <div class="empty-icon">H</div>
            <h2>Open a hiring round from the rail</h2>
            <p>
              Paste the job, drop PDF or TXT resumes, then screen. Hover the cards,
              open a profile, pin a shortlist. Every score is math you can explain.
            </p>
            <div class="workflow">
              <div class="workflow-card">
                <span class="step">01</span>
                <b>Frame the role</b>
                <span>Title, must-haves, preferred skills</span>
              </div>
              <div class="workflow-card">
                <span class="step">02</span>
                <b>Bring the pool</b>
                <span>Batch resumes in one pass</span>
              </div>
              <div class="workflow-card">
                <span class="step">03</span>
                <b>Watch the ranking</b>
                <span>Live bars, rings, skill evidence</span>
              </div>
              <div class="workflow-card">
                <span class="step">04</span>
                <b>Make the call</b>
                <span>Profiles, compare, export</span>
              </div>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()


# ============================================================
# RESULTS SETUP
# ============================================================
cands = result.get("candidates") or []
weights = result.get("weights") or DEFAULT_WEIGHTS
job = result.get("job") or {}
persistent_shortlist = get_shortlist_entries()
persistent_ids = {
    str(entry.get("candidate_id"))
    for entry in persistent_shortlist
    if entry.get("job_title") == (job.get("title") or "")
}
persistent_entry_by_candidate = {
    str(entry.get("candidate_id")): entry
    for entry in persistent_shortlist
    if entry.get("job_title") == (job.get("title") or "")
}

for warning in result.get("warnings") or []:
    st.warning(warning)

if result.get("errors"):
    with st.expander(
        f"{len(result['errors'])} resume(s) could not be processed",
        icon=":material/error:",
    ):
        for err in result["errors"]:
            st.write(f"**{err.get('filename', 'File')}** — {err.get('error', 'Unknown error')}")

if not cands:
    st.error("No candidates could be evaluated. Review the processing errors above.")
    st.stop()

full_df = to_dataframe(cands, threshold)
n_short = int((full_df["Final"] >= threshold).sum())
avg_score = float(full_df["Final"].mean())
avg_required = float(full_df["Required"].mean())
top = cands[0]


# ============================================================
# RESULTS HEADER
# ============================================================
took = float(st.session_state.took or 0)
role_name = escape(str(job.get("title") or "this role"))
top_name = escape(cname(top))
st.markdown(
    f"""
    <div class="command-bar">
      <div>
        <h2>{role_name}</h2>
        <span>Hiring round ready · {len(cands)} resumes · {took:.1f}s on this machine</span>
      </div>
      <span>Threshold {threshold} · shortlist {n_short}</span>
    </div>
    <div class="kpi-grid">
      <div class="kpi">
        <div class="kpi-label">Pool size</div>
        <div class="kpi-value">{len(cands)}</div>
        <div class="kpi-help">Resumes scored this round</div>
      </div>
      <div class="kpi">
        <div style="float:right">{ring_html(avg_score)}</div>
        <div class="kpi-label">Mean fit</div>
        <div class="kpi-value">{avg_score:.1f}</div>
        <div class="kpi-help">Average final score</div>
      </div>
      <div class="kpi">
        <div style="float:right">{ring_html(float(top["scores"]["final"]))}</div>
        <div class="kpi-label">Lead candidate</div>
        <div class="kpi-value">{float(top["scores"]["final"]):.1f}</div>
        <div class="kpi-help">{top_name}</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Above the line</div>
        <div class="kpi-value">{n_short}</div>
        <div class="kpi-help">Score ≥ {threshold}</div>
      </div>
      <div class="kpi">
        <div style="float:right">{ring_html(avg_required)}</div>
        <div class="kpi-label">Required skills</div>
        <div class="kpi-value">{avg_required:.0f}%</div>
        <div class="kpi-help">Average coverage</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# TABS
# ============================================================
tabs = st.tabs(
    [
        "Shortlist",
        "Compare",
        "Candidate",
        "Decision brief",
        "How scoring works",
    ]
)
t_rank, t_compare, t_profile, t_report, t_method = tabs


# ============================================================
# SHORTLIST
# ============================================================
with t_rank:
    f1, f2, f3 = st.columns([1, 1, 1.4])
    min_score = f1.slider("Minimum final score", 0, 100, 0, 5)
    min_required = f2.slider("Minimum required-skill score", 0, 100, 0, 5)
    name_q = f3.text_input("Search candidates", placeholder="Search by candidate name")

    visible = [
        c
        for c in cands
        if float(c["scores"]["final"]) >= min_score
        and float(c["scores"]["required_skills"]) >= min_required
        and name_q.strip().lower() in cname(c).lower()
    ]

    if not visible:
        st.info("No candidates match the current filters.")
    else:
        st.markdown(
            '<div class="section-title"><h3>Candidate shortlist</h3>'
            f'<span>Showing {len(visible)} of {len(cands)} candidates</span></div>',
            unsafe_allow_html=True,
        )

        podium = st.columns(min(3, len(visible)))
        for col, candidate in zip(podium, visible[:3]):
            with col:
                s = candidate["scores"]
                label, bg, fg = status_style(float(s["final"]), threshold)
                st.markdown(
                    f"""
                    <div class="podium">
                      <div style="display:flex;justify-content:space-between;align-items:center">
                        <span class="rank-number">#{escape(str(candidate.get('rank', '?')))}</span>
                        {ring_html(float(s['final']))}
                      </div>
                      <div class="candidate-name">{escape(cname(candidate))}</div>
                      <div class="candidate-meta">{label} · {escape(str(candidate.get('email') or candidate.get('filename') or 'Resume'))}</div>
                      <div class="big-score">{float(s['final']):.1f}</div>
                      {score_bar(s, weights)}
                      <div class="candidate-meta">
                        {len(sk(candidate, 'matched_required'))} required matched ·
                        {len(sk(candidate, 'missing_required'))} missing
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.markdown(legend_html(weights), unsafe_allow_html=True)

        st.markdown(
            '<div class="section-title"><h3>Ranking matrix</h3>'
            '<span>Select a row to open the candidate spotlight</span></div>',
            unsafe_allow_html=True,
        )

        visible_df = to_dataframe(visible, threshold)
        event = st.dataframe(
            visible_df,
            hide_index=True,
            width="stretch",
            on_select="rerun",
            selection_mode="single-row",
            key="rank_table",
            column_config={
                **{
                    col: st.column_config.ProgressColumn(
                        col,
                        min_value=0,
                        max_value=100,
                        format="%.1f",
                    )
                    for col in SCORE_COLS
                },
                "Rank": st.column_config.NumberColumn(width="small"),
            },
        )

        rows = event.selection.rows
        selected = visible[rows[0]] if rows else visible[0]
        st.session_state.spotlight = cid(selected)

        s = selected["scores"]
        with st.container(border=True):
            st.markdown(
                f"**Candidate spotlight · {clabel(selected)} · {s['final']:.1f}/100**"
            )
            q1, q2 = st.columns([1.25, 1])
            with q1:
                st.write(selected.get("summary") or "No summary available.")
            with q2:
                st.markdown(
                    f'<div class="section-label">Matched required</div>{badges(sk(selected, "matched_required"), "green")}',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f'<div class="section-label">Missing required</div>{badges(sk(selected, "missing_required"), "red")}',
                    unsafe_allow_html=True,
                )

        g1, g2 = st.columns(2)

        with g1:
            st.markdown("##### Score composition")
            long = pd.DataFrame(
                [
                    {
                        "Candidate": clabel(c),
                        "Component": label,
                        "Points": round(
                            float(c["scores"].get(key, 0))
                            * float(weights.get(key, 0)),
                            2,
                        ),
                    }
                    for c in visible
                    for key, label in PARTS
                ]
            )
            chart = (
                alt.Chart(long)
                .mark_bar()
                .encode(
                    y=alt.Y(
                        "Candidate:N",
                        sort=[clabel(c) for c in visible],
                        title=None,
                    ),
                    x=alt.X(
                        "sum(Points):Q",
                        title="Weighted points",
                        scale=alt.Scale(domain=[0, 100]),
                    ),
                    color=alt.Color(
                        "Component:N",
                        sort=[x[1] for x in PARTS],
                        scale=alt.Scale(range=COLORS),
                        legend=alt.Legend(
                            orient="bottom",
                            title=None,
                        ),
                    ),
                    tooltip=["Candidate", "Component", "Points"],
                )
                .properties(height=max(260, 62 * len(visible)))
            )
            # Give each candidate a full row so names never collide vertically.
            chart = chart.configure_axis(
                labelFontSize=11,
                labelLimit=190,
                labelPadding=8,
            )
            st.altair_chart(chart, width="stretch")

        with g2:
            st.markdown("##### Semantic fit vs required skills")
            scatter = pd.DataFrame(
                [
                    {
                        "Candidate": clabel(c),
                        "Semantic": float(c["scores"]["semantic"]),
                        "Required": float(c["scores"]["required_skills"]),
                        "Final": float(c["scores"]["final"]),
                        "Status": status_of(float(c["scores"]["final"]), threshold),
                    }
                    for c in visible
                ]
            )
            chart = (
                alt.Chart(scatter)
                .mark_circle(opacity=0.88)
                .encode(
                    x=alt.X(
                        "Semantic:Q",
                        title="Semantic fit",
                        scale=alt.Scale(domain=[0, 100], nice=False),
                        axis=alt.Axis(tickCount=6),
                    ),
                    y=alt.Y(
                        "Required:Q",
                        title="Required skills",
                        scale=alt.Scale(domain=[0, 100]),
                    ),
                    size=alt.Size(
                        "Final:Q",
                        scale=alt.Scale(range=[70, 360]),
                        legend=None,
                    ),
                    color=alt.Color(
                        "Status:N",
                        scale=alt.Scale(
                            domain=["Shortlisted", "Below threshold"],
                            range=["#3F6B5C", "#D4B483"],
                        ),
                        legend=alt.Legend(orient="bottom", title=None),
                    ),
                    tooltip=["Candidate", "Semantic", "Required", "Final"],
                )
                .properties(height=300)
                .interactive()
                .configure_axis(labelFontSize=11, labelPadding=6)
            )
            st.altair_chart(chart, width="stretch")


# ============================================================
# COMPARE
# ============================================================
with t_compare:
    visible_for_compare = cands
    options = [clabel(c) for c in visible_for_compare]
    picked = st.multiselect(
        "Choose candidates to compare",
        options,
        default=options[: min(3, len(options))],
        max_selections=4,
        help="Compare up to four candidates across every scoring dimension.",
    )

    mapping = {clabel(c): c for c in visible_for_compare}
    chosen = [mapping[x] for x in picked]

    if len(chosen) < 2:
        st.info("Choose at least two candidates to activate the comparison.")
    else:
        compare_long = pd.DataFrame(
            [
                {
                    "Candidate": clabel(c),
                    "Component": label,
                    "Score": float(c["scores"][key]),
                }
                for c in chosen
                for key, label in PARTS + (("final", "Final"),)
            ]
        )

        chart = (
            alt.Chart(compare_long)
            .mark_bar()
            .encode(
                x=alt.X(
                    "Component:N",
                    sort=[x[1] for x in PARTS] + ["Final"],
                    title=None,
                ),
                xOffset="Candidate:N",
                y=alt.Y(
                    "Score:Q",
                    title="Score",
                    scale=alt.Scale(domain=[0, 100]),
                ),
                color=alt.Color(
                    "Candidate:N",
                    scale=alt.Scale(range=COLORS),
                    legend=alt.Legend(orient="bottom", title=None),
                ),
                tooltip=["Candidate", "Component", "Score"],
            )
            .properties(height=350)
        )
        st.altair_chart(chart, width="stretch")

        comparison = {}
        for c in chosen:
            comparison[clabel(c)] = {
                "Final score": f"{float(c['scores']['final']):.1f}",
                "Required skills": (
                    f"{len(sk(c, 'matched_required'))}/"
                    f"{len(sk(c, 'matched_required')) + len(sk(c, 'missing_required'))}"
                ),
                "Missing required": ", ".join(sk(c, "missing_required")) or "None",
                "Preferred matched": ", ".join(sk(c, "matched_preferred")) or "None",
                "Experience entries": str(len(c.get("experience") or [])),
                "Projects found": str(len(c.get("projects") or [])),
            }
        st.dataframe(
            pd.DataFrame(comparison),
            width="stretch",
        )


# ============================================================
# CANDIDATE PROFILE
# ============================================================
with t_profile:
    if not cands:
        st.info("No candidate profile is available.")
    else:
        labels = [clabel(c) for c in cands]
        initial_index = 0
        if st.session_state.spotlight in [cid(c) for c in cands]:
            initial_index = [
                cid(c) for c in cands
            ].index(st.session_state.spotlight)

        selected_label = st.selectbox(
            "Candidate spotlight",
            labels,
            index=initial_index,
        )
        candidate = cands[labels.index(selected_label)]
        st.session_state.spotlight = cid(candidate)

        s = candidate["scores"]
        final = float(s["final"])
        status, bg, fg = status_style(final, threshold)

        head, contact = st.columns([1.5, 1])

        with head:
            st.markdown(
                f"""
                <div class="profile-head">
                  <div style="display:flex;gap:.85rem;align-items:center">
                    <div class="avatar">{escape(initials(cname(candidate)))}</div>
                    <div>
                      <div class="profile-title">{escape(cname(candidate))}</div>
                      <div class="profile-sub">
                        Rank #{escape(str(candidate.get('rank', '?')))} · {escape(str(candidate.get('filename') or 'Resume'))}
                      </div>
                      <div style="margin-top:.4rem">
                        <span style="display:inline-block;background:{bg};color:{fg};
                        padding:.24rem .6rem;border-radius:999px;font-size:.62rem;font-weight:700;letter-spacing:.06em">
                        {status}
                        </span>
                      </div>
                    </div>
                  </div>
                  <div style="display:flex;align-items:center;gap:.75rem">
                    {ring_html(final)}
                    <div>
                      <div class="profile-score">{final:.1f}</div>
                      <div class="profile-sub" style="text-align:right">overall fit</div>
                    </div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            candidate_key = str(cid(candidate))
            saved_entry = persistent_entry_by_candidate.get(candidate_key)
            is_persisted = saved_entry is not None

            if is_persisted:
                st.success("Saved to persistent shortlist.", icon="⭐")
                if st.button(
                    "Remove from shortlist",
                    key=f"remove_shortlist_{candidate_key}",
                    width="stretch",
                    icon=":material/star_outline:",
                ):
                    if delete_shortlist_entry(int(saved_entry["id"])):
                        st.session_state.pins.discard(candidate_key)
                        st.rerun()
            else:
                if st.button(
                    "Add to shortlist",
                    key=f"add_shortlist_{candidate_key}",
                    width="stretch",
                    type="primary",
                    icon=":material/star:",
                ):
                    report_text = candidate_report(candidate, job, threshold)
                    if add_shortlist_entry(candidate, job.get("title") or "Role not specified", report_text):
                        st.session_state.pins.add(candidate_key)
                        st.rerun()

            report_slug = "_".join(str(cname(candidate)).split()) or "candidate"
            st.download_button(
                "Download candidate report",
                candidate_report(candidate, job, threshold),
                f"candidate_report_{report_slug}.txt",
                "text/plain",
                width="stretch",
                icon=":material/download:",
                help="Download this candidate's score breakdown, skills, summary, education, experience and projects.",
            )

        with contact:
            st.markdown(
                f"""
                <div class="contact-card">
                <div class="section-label">Contact dossier</div>
                <b>Email</b> · {escape(str(candidate.get('email') or 'Not detected'))}<br>
                <b>Phone</b> · {escape(str(candidate.get('phone') or 'Not detected'))}<br>
                <b>LinkedIn</b> · {escape(str(candidate.get('linkedin') or 'Not detected'))}<br>
                <b>GitHub</b> · {escape(str(candidate.get('github') or 'Not detected'))}<br>
                <b>Portfolio</b> · {escape(str(candidate.get('portfolio') or 'Not detected'))}
                </div>
                """,
                unsafe_allow_html=True,
            )

        metrics = st.columns(5, gap="small")
        metrics[0].metric("Final", f"{final:.1f}", help="Overall candidate fit score")
        for col, (key, label) in zip(metrics[1:], PARTS):
            col.metric(
                label,
                f"{float(s.get(key, 0)):.1f}",
                help=f"Weight {float(weights.get(key, 0)):.0%}",
            )

        st.markdown(score_bar(s, weights) + legend_html(weights), unsafe_allow_html=True)

        a, b = st.columns(2)

        with a:
            with st.container(border=True):
                st.markdown("**Required capabilities**")
                st.markdown(
                    f'<div class="section-label">Matched</div>{badges(sk(candidate, "matched_required"), "green")}',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f'<div class="section-label" style="margin-top:.55rem">Missing</div>{badges(sk(candidate, "missing_required"), "red")}',
                    unsafe_allow_html=True,
                )

        with b:
            with st.container(border=True):
                st.markdown("**Preferred capabilities**")
                st.markdown(
                    f'<div class="section-label">Matched</div>{badges(sk(candidate, "matched_preferred"), "blue")}',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f'<div class="section-label" style="margin-top:.55rem">Missing</div>{badges(sk(candidate, "missing_preferred"), "purple")}',
                    unsafe_allow_html=True,
                )

        if candidate.get("summary"):
            st.markdown(
                f"""
                <div class="section-title">
                  <h3>AI recruiter brief</h3>
                  <span>Grounded in extracted resume evidence</span>
                </div>
                <div class="ai-summary">{escape(str(candidate["summary"]))}</div>
                """,
                unsafe_allow_html=True,
            )

        render_input_source(candidate)
        render_interview_questions(candidate)

        # Equal-height candidate detail cards.
        e1, e2, e3 = st.columns(3, gap="medium")

        education = candidate.get("education") or []
        education_items = []
        for item in education:
            details = " · ".join(
                str(x)
                for x in [
                    item.get("degree"),
                    item.get("field"),
                    item.get("institution"),
                    item.get("graduation_year"),
                ]
                if x
            )
            education_items.append(
                f'<div class="profile-detail-item">'
                f'<div class="profile-detail-name">{escape(str(item.get("degree") or "Degree"))}</div>'
                f'<div class="profile-detail-copy">{escape(details)}</div>'
                f'</div>'
            )
        education_html = "".join(education_items) or '<div class="profile-detail-empty">No education details detected.</div>'

        experience = candidate.get("experience") or []
        experience_items = []
        for item in experience[:6]:
            role = item.get("job_title") or "Role not stated"
            company = item.get("company") or "Company not stated"
            dates = f'{item.get("start_date") or "?"} → {item.get("end_date") or "Present"}'
            experience_items.append(
                f'<div class="profile-detail-item">'
                f'<div class="profile-detail-name">{escape(str(role))}</div>'
                f'<div class="profile-detail-copy">{escape(str(company))} · {escape(str(dates))}</div>'
                f'</div>'
            )
        experience_html = "".join(experience_items) or '<div class="profile-detail-empty">No experience details detected.</div>'

        projects = candidate.get("projects") or []
        project_items = []
        for item in projects[:6]:
            name = item.get("name") or "Project"
            tech = item.get("technologies") or []
            tech_text = ", ".join(map(str, tech))
            project_items.append(
                f'<div class="profile-detail-item">'
                f'<div class="profile-detail-name">{escape(str(name))}</div>'
                f'<div class="profile-detail-copy">{escape(tech_text) if tech_text else "Project details detected."}</div>'
                f'</div>'
            )
        project_html = "".join(project_items) or '<div class="profile-detail-empty">No project details detected.</div>'

        with e1:
            st.markdown(
                f'<div class="profile-detail-card"><div class="profile-detail-title">Education</div>{education_html}</div>',
                unsafe_allow_html=True,
            )

        with e2:
            st.markdown(
                f'<div class="profile-detail-card"><div class="profile-detail-title">Experience</div>{experience_html}</div>',
                unsafe_allow_html=True,
            )

        with e3:
            st.markdown(
                f'<div class="profile-detail-card"><div class="profile-detail-title">Projects</div>{project_html}</div>',
                unsafe_allow_html=True,
            )

# ============================================================
# REPORT
# ============================================================
with t_report:
    report = result.get("recruitment_report") or "No recruitment report was generated."

    with st.container(border=True):
        st.markdown("### Recruitment decision brief")
        st.markdown(report.replace("\n", "  \n"))

    persistent_ids = {
        str(entry.get("candidate_id"))
        for entry in get_shortlist_entries()
        if entry.get("job_title") == (job.get("title") or "")
    }
    pinned = [c for c in cands if str(cid(c)) in persistent_ids]
    shortlist = pinned or [
        c for c in cands if float(c["scores"]["final"]) >= threshold
    ]

    st.markdown(
        f'<div class="section-title"><h3>Decision shortlist</h3>'
        f'<span>{len(shortlist)} candidate(s)</span></div>',
        unsafe_allow_html=True,
    )

    if shortlist:
        st.dataframe(
            to_dataframe(shortlist, threshold)[
                ["Rank", "Candidate", "Status", "Final", "Required met"]
            ],
            hide_index=True,
            width="stretch",
            column_config={
                "Final": st.column_config.ProgressColumn(
                    "Final",
                    min_value=0,
                    max_value=100,
                    format="%.1f",
                )
            },
        )
    else:
        st.info("No candidate currently meets the shortlist threshold.")

    st.markdown("##### Optional candidate report")
    report_options = {clabel(c): c for c in cands}
    selected_report_label = st.selectbox(
        "Choose a candidate if you want an individual report",
        list(report_options.keys()),
        key="candidate_report_selector",
    )
    selected_report_candidate = report_options[selected_report_label]
    selected_report_slug = "_".join(str(cname(selected_report_candidate)).split()) or "candidate"
    st.download_button(
        f"Download report · {cname(selected_report_candidate)}",
        candidate_report(selected_report_candidate, job, threshold),
        f"candidate_report_{selected_report_slug}.txt",
        "text/plain",
        width="stretch",
        icon=":material/person_search:",
    )

    slug = (job.get("title") or "job").replace(" ", "_")
    d1, d2, d3, d4 = st.columns(4)

    d1.download_button(
        "Ranking CSV",
        export_csv(cands),
        f"ranking_{slug}.csv",
        "text/csv",
        width="stretch",
        icon=":material/download:",
    )
    d2.download_button(
        "Shortlist CSV",
        export_csv(shortlist),
        f"shortlist_{slug}.csv",
        "text/csv",
        width="stretch",
        icon=":material/download:",
        disabled=not shortlist,
    )
    d3.download_button(
        "Full JSON",
        json.dumps(result, indent=2),
        f"results_{slug}.json",
        "application/json",
        width="stretch",
        icon=":material/download:",
    )
    d4.download_button(
        "Report TXT",
        report,
        f"report_{slug}.txt",
        "text/plain",
        width="stretch",
        icon=":material/download:",
    )


# ============================================================
# METHODOLOGY
# ============================================================
with t_method:
    st.markdown("### How HireSight AI makes the decision")

    formula = "Final = " + " + ".join(
        f"{float(weights.get(key, 0)):.2f} × {label}"
        for key, label in PARTS
    )
    st.code(formula, language=None)

    methodology_cards = [
        ("01", "Semantic intelligence", "BGE-M3 converts the job description and candidate resume into local embeddings. Cosine similarity provides the semantic-fit signal."),
        ("02", "Capability matching", "Required and preferred skills are matched against the configured skill dictionary and aliases. The system does not invent missing skills."),
        ("03", "Deterministic ranking", "The final score is computed from the configured weighted components. The language model does not modify scores or rankings."),
        ("04", "Experience relevance", "Candidate experience is evaluated against the role requirements to produce an experience-fit signal."),
        ("05", "Explainable output", "Every candidate exposes matched skills, missing skills, score components, education, experience, projects and an AI-generated brief."),
        ("06", "Local-first architecture", "The frontend communicates only with the local FastAPI service. Embeddings and language-model generation can run locally through Ollama."),
    ]

    for row_start in range(0, len(methodology_cards), 2):
        cols = st.columns(2, gap="large")
        for col, (number, title, description) in zip(cols, methodology_cards[row_start:row_start + 2]):
            with col:
                st.markdown(
                    f'''<div class="method-card">
                      <div class="method-number">{number}</div>
                      <div class="method-title">{title}</div>
                      <div class="method-copy">{description}</div>
                    </div>''',
                    unsafe_allow_html=True,
                )

    st.markdown("### Processing pipeline")
    pipeline = [
        ("01", "Resume parsing", "PDF/TXT → clean text"),
        ("02", "Section detection", "Resume structure"),
        ("03", "Information extraction", "Skills, education, experience"),
        ("04", "JD processing", "Required vs preferred"),
        ("05", "BGE-M3 embeddings", "Local semantic vectors"),
        ("06", "Similarity", "Cosine relevance"),
        ("07", "Skill matching", "Deterministic capability evidence"),
        ("08", "Scoring", "Weighted final score"),
        ("09", "Ranking", "Score + required-skill tie-break"),
        ("10", "AI explanation", "Grounded summary/report"),
    ]
    for row_start in range(0, len(pipeline), 5):
        cols = st.columns(5, gap="medium")
        for col, (number, title, description) in zip(cols, pipeline[row_start:row_start + 5]):
            with col:
                st.markdown(
                    f'''<div class="pipeline-card">
                      <div class="pipeline-number">{number}</div>
                      <div class="pipeline-title">{title}</div>
                      <div class="pipeline-copy">{description}</div>
                    </div>''',
                    unsafe_allow_html=True,
                )
