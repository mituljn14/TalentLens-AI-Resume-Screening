"""
Shared UI helpers for the TalentLens HR Dashboard (Streamlit multipage app).

Contains:
- Stripe-style global theme injection
- Session state initialization
- Shared sidebar controls (role, data source mode, active job, refresh)
- Small UI utilities (badges, metric cards, formatting)
"""

from __future__ import annotations

import os
import sys
from typing import Any

import streamlit as st

# Ensure frontend/ is importable when pages run from frontend/pages/.
_FRONTEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _FRONTEND_DIR not in sys.path:
    sys.path.insert(0, _FRONTEND_DIR)

from api_client import (  # noqa: E402
    APIClientError,
    get_candidates,
    get_data_source_mode,
    get_dataset_status,
    get_jobs,
    set_data_source_mode,
)

ROLE_OPTIONS = ["HR Recruiter", "Hiring Manager", "Admin"]
MODE_LABELS = {
    "mock": "1. Built-in Mock Data",
    "kaggle": "2. Kaggle Dataset (CSV / Local PDFs)",
    "team": "3. Live Team Backend/DB",
}
MODE_BY_LABEL = {v: k for k, v in MODE_LABELS.items()}


def apply_stripe_theme() -> None:
    """Apply Stripe Dashboard visual design system."""
    st.markdown(
        """
        <style>
        /* Import crisp Inter font like Stripe */
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        :root {
            --stripe-bg: #F6F9FC;
            --stripe-surface: #FFFFFF;
            --stripe-border: #E3E8EE;
            --stripe-primary: #635BFF;
            --stripe-primary-hover: #5449EB;
            --stripe-text: #0A2540;
            --stripe-muted: #425466;
            --stripe-muted-2: #697386;
            --stripe-teal: #00D4B6;
            --stripe-slate: #8792A2;
            --stripe-shadow: 0 2px 5px rgba(50, 50, 93, 0.04), 0 1px 1px rgba(0, 0, 0, 0.03);
            --stripe-radius: 8px;
        }

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
            color: #0A2540;
        }

        /* Clean main background & balanced padding */
        .stApp {
            background-color: #F6F9FC;
            color: #0A2540;
        }
        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1200px;
        }

        /* Sidebar styling */
        section[data-testid="stSidebar"] {
            background-color: #FFFFFF !important;
            border-right: 1px solid #E3E8EE;
        }
        [data-testid="stSidebar"] > div:first-child {
            padding-top: 1rem;
        }
        [data-testid="stSidebarNav"] {
            padding-top: 0.25rem;
            border-bottom: 1px solid #E3E8EE;
            margin-bottom: 0.75rem;
        }
        [data-testid="stSidebarNav"] span {
            color: #0A2540 !important;
            font-weight: 600;
        }

        .tl-sidebar-brand {
            padding: 0.25rem 0 1rem 0;
            border-bottom: 1px solid #E3E8EE;
            margin-bottom: 1rem;
        }
        .tl-sidebar-brand-title {
            font-size: 1.25rem;
            font-weight: 700;
            color: #0A2540;
            line-height: 1.2;
            margin: 0;
            letter-spacing: -0.02em;
        }
        .tl-sidebar-brand-title span { color: #635BFF; }
        .tl-sidebar-brand-sub {
            font-size: 0.78rem;
            color: #425466;
            margin-top: 0.25rem;
        }

        /* Headings */
        h1 {
            font-size: 1.75rem !important;
            font-weight: 700 !important;
            letter-spacing: -0.02em !important;
            color: #0A2540 !important;
            margin-bottom: 0.25rem !important;
        }
        h2, h3, h4 {
            font-weight: 600 !important;
            color: #0A2540 !important;
            letter-spacing: -0.01em !important;
        }
        p, li, label, span, div {
            color: #0A2540;
        }
        .tl-muted, .tl-muted p, .tl-muted span, .stCaption, [data-testid="stCaptionContainer"] p {
            color: #425466 !important;
        }

        /* Stripe-style KPI Metric Cards */
        div[data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #E3E8EE;
            border-radius: 8px;
            padding: 16px 20px;
            box-shadow: 0 2px 5px rgba(50, 50, 93, 0.04), 0 1px 1px rgba(0, 0, 0, 0.03);
        }
        div[data-testid="stMetricLabel"] p,
        div[data-testid="stMetricLabel"] {
            font-size: 0.80rem !important;
            font-weight: 600 !important;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #425466 !important;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.65rem !important;
            font-weight: 700 !important;
            color: #0A2540 !important;
        }

        /* Custom metric cards (used across pages) */
        .tl-metric-card {
            background: #FFFFFF;
            border: 1px solid #E3E8EE;
            border-radius: 8px;
            padding: 16px 20px;
            box-shadow: 0 2px 5px rgba(50, 50, 93, 0.04), 0 1px 1px rgba(0, 0, 0, 0.03);
            min-height: 108px;
        }
        .tl-metric-label {
            color: #425466;
            font-size: 0.80rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 0.35rem;
        }
        .tl-metric-value {
            color: #0A2540;
            font-size: 1.75rem;
            font-weight: 700;
            line-height: 1.15;
            letter-spacing: -0.01em;
        }
        .tl-metric-delta {
            color: #697386;
            font-size: 0.78rem;
            margin-top: 0.4rem;
        }

        /* Generic card */
        .tl-card {
            background: #FFFFFF;
            border: 1px solid #E3E8EE;
            border-radius: 8px;
            padding: 18px 20px;
            box-shadow: 0 2px 5px rgba(50, 50, 93, 0.04), 0 1px 1px rgba(0, 0, 0, 0.03);
            margin-bottom: 1rem;
        }
        .tl-card-title {
            font-size: 0.98rem;
            font-weight: 600;
            color: #0A2540;
            margin-bottom: 0.25rem;
        }
        .tl-card-sub {
            font-size: 0.84rem;
            color: #425466;
            margin-bottom: 0.75rem;
            line-height: 1.55;
        }

        /* Section header */
        .tl-section-header {
            margin: 0.25rem 0 1rem 0;
        }
        .tl-section-header h2 {
            margin: 0 0 0.2rem 0;
            font-size: 1.25rem !important;
            font-weight: 600 !important;
            color: #0A2540 !important;
        }
        .tl-section-header p {
            margin: 0;
            color: #425466;
            font-size: 0.9rem;
        }

        /* Hero */
        .tl-hero {
            background: linear-gradient(135deg, #635BFF 0%, #7A73FF 100%);
            color: #FFFFFF;
            border-radius: 8px;
            padding: 1.75rem 1.75rem 1.5rem 1.75rem;
            margin-bottom: 1.25rem;
            box-shadow: 0 4px 12px rgba(99, 91, 255, 0.18);
            border: 1px solid rgba(99, 91, 255, 0.2);
        }
        .tl-hero h1 {
            color: #FFFFFF !important;
            margin: 0 0 0.35rem 0;
            font-size: 1.85rem !important;
            font-weight: 700 !important;
        }
        .tl-hero p {
            color: #E6EBF1 !important;
            margin: 0;
            font-size: 0.95rem;
            max-width: 860px;
            line-height: 1.6;
        }
        .tl-hero-badges { margin-top: 0.9rem; }
        .tl-hero-badge {
            display: inline-block;
            background: rgba(255,255,255,0.16);
            color: #FFFFFF;
            border: 1px solid rgba(255,255,255,0.24);
            padding: 0.28rem 0.7rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 600;
            margin: 0.2rem 0.35rem 0 0;
        }

        /* Badges */
        .tl-badge {
            display: inline-block;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 600;
            margin: 0.12rem 0.3rem 0.12rem 0;
            border: 1px solid transparent;
            white-space: nowrap;
            line-height: 1.4;
        }
        .tl-badge-green { background: #E3FCEF; color: #006644; border-color: #B7EBCB; }
        .tl-badge-red { background: #FEE2E2; color: #991B1B; border-color: #FECACA; }
        .tl-badge-amber { background: #FFF4E5; color: #9A3412; border-color: #FED7AA; }
        .tl-badge-blue { background: #EEF2FF; color: #4338CA; border-color: #C7D2FE; }
        .tl-badge-indigo { background: #EEF2FF; color: #4338CA; border-color: #C7D2FE; }
        .tl-badge-gray { background: #F6F9FC; color: #425466; border-color: #E3E8EE; }

        /* Primary Button (Stripe Indigo) */
        div.stButton > button[kind="primary"],
        div.stButton > button[data-testid="stBaseButton-primary"] {
            background-color: #635BFF !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 6px !important;
            font-weight: 600 !important;
            font-size: 0.88rem !important;
            padding: 0.5rem 1rem !important;
            box-shadow: 0 1px 3px rgba(50, 50, 93, 0.15) !important;
            transition: all 0.15s ease !important;
        }
        div.stButton > button[kind="primary"]:hover,
        div.stButton > button[data-testid="stBaseButton-primary"]:hover {
            background-color: #5449EB !important;
            box-shadow: 0 4px 6px rgba(50, 50, 93, 0.12) !important;
        }
        div.stButton > button {
            background-color: #FFFFFF;
            color: #0A2540;
            border: 1px solid #CBD5E1;
            border-radius: 6px;
            font-weight: 600;
            font-size: 0.88rem;
            padding: 0.5rem 1rem;
            box-shadow: 0 1px 2px rgba(50, 50, 93, 0.04);
            transition: all 0.15s ease;
        }
        div.stButton > button:hover {
            border-color: #A3ACB9;
            background-color: #F6F9FC;
        }

        /* Clean Inputs & Selectboxes */
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div,
        .stTextInput input,
        .stTextArea textarea {
            border-radius: 6px !important;
            border: 1px solid #CBD5E1 !important;
            background-color: #FFFFFF !important;
            color: #0A2540 !important;
        }

        /* File uploader */
        [data-testid="stFileUploaderDropzone"] {
            background: #F6F9FC !important;
            border: 1px dashed #CBD5E1 !important;
            border-radius: 8px !important;
        }

        /* Dataframes / Tables */
        div[data-testid="stDataFrame"] {
            background-color: #FFFFFF;
            border: 1px solid #E3E8EE;
            border-radius: 8px;
            overflow: hidden;
            box-shadow: 0 2px 5px rgba(50, 50, 93, 0.04);
        }

        /* Expanders */
        [data-testid="stExpander"] {
            background: #FFFFFF;
            border: 1px solid #E3E8EE;
            border-radius: 8px;
            box-shadow: none;
        }
        [data-testid="stExpander"] details summary p {
            color: #0A2540 !important;
            font-weight: 600;
        }

        /* Alerts */
        [data-testid="stAlert"] {
            border-radius: 8px;
        }

        /* Tabs */
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.5rem;
            background: transparent;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 6px;
            padding: 0.5rem 0.9rem;
            color: #425466;
            font-weight: 600;
        }

        hr {
            border-color: #E3E8EE;
            margin: 1.25rem 0;
        }

        /* Plotly chart container */
        .js-plotly-plot, .stPlotlyChart {
            border-radius: 8px;
        }

        /* Stripe-style Interview Question Card */
        .stripe-card {
            background-color: #FFFFFF;
            border: 1px solid #E3E8EE;
            border-radius: 8px;
            padding: 18px 20px;
            margin-bottom: 12px;
            box-shadow: 0 2px 5px rgba(50, 50, 93, 0.04), 0 1px 1px rgba(0, 0, 0, 0.03);
            color: #0A2540;
        }
        .stripe-card-title {
            font-size: 0.95rem;
            font-weight: 600;
            color: #0A2540;
            margin-top: 8px;
            line-height: 1.55;
        }
        .stripe-badge {
            display: inline-block;
            padding: 2px 8px;
            border-radius: 12px;
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.02em;
            margin-right: 6px;
        }
        .badge-easy { background: #E3FCEF; color: #006644; }
        .badge-medium { background: #FFF4E5; color: #9A3412; }
        .badge-hard { background: #FEE2E2; color: #991B1B; }
        .badge-skill { background: #EEF2FF; color: #4338CA; }

        /* Small note */
        .tl-note {
            color: #425466 !important;
            font-size: 0.84rem;
        }
        </style>
    """,
        unsafe_allow_html=True,
    )


def inject_css() -> None:
    """Backward-compatible alias for theme injection."""
    apply_stripe_theme()


def render_question_card(q_num: Any, difficulty: Any, focus: Any, question_text: Any) -> None:
    """Render a Stripe-style interview question card."""
    diff_text = str(difficulty or "Medium")
    diff_lower = diff_text.lower()
    badge_class = "badge-easy" if "easy" in diff_lower else ("badge-hard" if "hard" in diff_lower else "badge-medium")
    q_safe = str(question_text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    focus_safe = str(focus or "N/A").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    diff_safe = diff_text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    st.markdown(
        f"""
        <div class="stripe-card">
            <div>
                <span class="stripe-badge badge-skill">Q{q_num}</span>
                <span class="stripe-badge {badge_class}">{diff_safe}</span>
                <span style="font-size: 0.78rem; color: #425466; font-weight: 500;">Focus: {focus_safe}</span>
            </div>
            <div class="stripe-card-title">{q_safe}</div>
        </div>
    """,
        unsafe_allow_html=True,
    )


def init_state() -> None:
    """Initialize shared session state (safe to call on every page)."""
    defaults = {
        "jobs_cache": [],
        "selected_job_id": None,
        "selected_candidate_id": None,
        "interview_kits": {},
        "bias_reports": {},
        "last_upload_result": None,
        "data_source_mode": get_data_source_mode(),
        "dataset_status": None,
        "last_dataset_load": None,
        "api_error": None,
        "role": "HR Recruiter",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
    # Keep api_client mode in sync.
    set_data_source_mode(st.session_state.get("data_source_mode", "mock"))


def _refresh_jobs_for_mode(mode: str) -> None:
    st.session_state["data_source_mode"] = mode
    set_data_source_mode(mode)
    st.session_state["dataset_status"] = None
    st.session_state["last_upload_result"] = None
    st.session_state["api_error"] = None
    try:
        st.session_state["jobs_cache"] = get_jobs()
    except APIClientError as exc:
        st.session_state["jobs_cache"] = []
        st.session_state["api_error"] = str(exc)
    jobs = st.session_state["jobs_cache"]
    st.session_state["selected_job_id"] = jobs[0]["job_id"] if jobs else None


def get_jobs_cached(force_refresh: bool = False) -> list[dict[str, Any]]:
    if force_refresh or not st.session_state.get("jobs_cache"):
        try:
            st.session_state["jobs_cache"] = get_jobs()
            st.session_state["api_error"] = None
        except APIClientError as exc:
            st.session_state["jobs_cache"] = []
            st.session_state["api_error"] = str(exc)
    return st.session_state.get("jobs_cache", [])


def ensure_selected_job(jobs: list[dict[str, Any]]) -> str | None:
    if not jobs:
        st.session_state["selected_job_id"] = None
        return None
    valid_ids = [j["job_id"] for j in jobs]
    if st.session_state.get("selected_job_id") not in valid_ids:
        st.session_state["selected_job_id"] = valid_ids[0]
    return st.session_state["selected_job_id"]


def get_job(job_id: str | None, jobs: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not job_id:
        return None
    for job in jobs:
        if job.get("job_id") == job_id:
            return job
    return None


def load_candidates_safe(job_id: str | None) -> list[dict[str, Any]]:
    if not job_id:
        return []
    try:
        candidates = get_candidates(job_id)
        st.session_state["api_error"] = None
        return candidates
    except APIClientError as exc:
        st.session_state["api_error"] = str(exc)
        return []


def render_sidebar() -> dict[str, Any]:
    """Render global sidebar controls and return page context."""
    with st.sidebar:
        st.markdown(
            """
<div class="tl-sidebar-brand">
  <div class="tl-sidebar-brand-title">Talent<span>Lens</span></div>
  <div class="tl-sidebar-brand-sub">AI Resume Screening & Hiring Dashboard</div>
</div>
""",
            unsafe_allow_html=True,
        )

        role = st.selectbox("Role", ROLE_OPTIONS, index=ROLE_OPTIONS.index(st.session_state.get("role", "HR Recruiter")) if st.session_state.get("role") in ROLE_OPTIONS else 0)
        st.session_state["role"] = role

        st.markdown("**Data Source Mode**")
        current_mode = st.session_state.get("data_source_mode", "mock")
        if current_mode == "fastapi":  # backward compat
            current_mode = "team"
            st.session_state["data_source_mode"] = "team"
        mode_labels = list(MODE_LABELS.values())
        default_label = MODE_LABELS.get(current_mode, MODE_LABELS["mock"])
        selected_label = st.radio(
            "Data Source Mode",
            options=mode_labels,
            index=mode_labels.index(default_label),
            label_visibility="collapsed",
        )
        selected_mode = MODE_BY_LABEL[selected_label]
        if selected_mode != current_mode:
            _refresh_jobs_for_mode(selected_mode)
            st.rerun()

        if selected_mode == "kaggle":
            status = st.session_state.get("dataset_status")
            if status is None:
                try:
                    status = get_dataset_status()
                    st.session_state["dataset_status"] = status
                except Exception:
                    status = None
            if status:
                if status.get("csv_available"):
                    st.caption(f"Kaggle CSV: {status.get('csv_rows', 0)} resumes loaded")
                elif status.get("csv_error"):
                    st.caption("Kaggle CSV: not available")
                if status.get("pdf_categories"):
                    st.caption(f"Local PDF categories: {len(status.get('pdf_categories', []))}")
        elif selected_mode == "team":
            st.caption("Live mode: uses team DB (database/models.py). FastAPI fallback if DB unavailable.")
            st.caption(f"API fallback: {os.getenv('API_BASE_URL', 'http://localhost:8000')}")

        if st.button("Refresh Jobs", use_container_width=True):
            try:
                st.session_state["jobs_cache"] = get_jobs()
                st.session_state["api_error"] = None
                st.session_state["dataset_status"] = None
            except APIClientError as exc:
                st.session_state["jobs_cache"] = []
                st.session_state["api_error"] = str(exc)
            st.rerun()

        jobs = get_jobs_cached()
        selected_job_id = ensure_selected_job(jobs)
        job_labels = {j["job_id"]: f"{j['title']} ({j['job_id']})" for j in jobs}
        if jobs:
            selected_job_id = st.selectbox(
                "Active Job Posting",
                options=list(job_labels.keys()),
                index=list(job_labels.keys()).index(selected_job_id) if selected_job_id in job_labels else 0,
                format_func=lambda jid: job_labels[jid],
            )
            st.session_state["selected_job_id"] = selected_job_id
        else:
            if st.session_state.get("api_error") and get_data_source_mode() in {"fastapi", "team"}:
                st.error("Cannot reach Team Backend/DB.")
                st.caption(st.session_state["api_error"])
                st.info("Check DB dependencies/path or start FastAPI (default http://localhost:8000), or switch to Mock/Kaggle mode.")
            else:
                st.info("No jobs available. Create one in 'Create Job & Upload'.")

        st.divider()
        st.markdown("**Environment (optional)**")
        st.code("OPENAI_API_KEY / GROQ_API_KEY / GEMINI_API_KEY", language="text")

    jobs = st.session_state.get("jobs_cache", [])
    selected_job = get_job(st.session_state.get("selected_job_id"), jobs)
    candidates = load_candidates_safe(selected_job["job_id"]) if selected_job else []

    # Surface backend error on page (non-sidebar) for visibility.
    if st.session_state.get("api_error") and get_data_source_mode() in {"fastapi", "team"}:
        st.error("Backend/DB request failed. Check backend status or switch data source mode.")
        st.caption(st.session_state.get("api_error"))

    return {
        "role": st.session_state.get("role", "HR Recruiter"),
        "jobs": jobs,
        "selected_job": selected_job,
        "selected_job_id": st.session_state.get("selected_job_id"),
        "candidates": candidates,
        "data_source_mode": get_data_source_mode(),
    }


def badge_html(text: str, kind: str = "gray") -> str:
    cls = {
        "green": "tl-badge-green",
        "red": "tl-badge-red",
        "amber": "tl-badge-amber",
        "blue": "tl-badge-blue",
        "indigo": "tl-badge-indigo",
        "gray": "tl-badge-gray",
    }.get(kind, "tl-badge-gray")
    safe = str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return f"<span class='tl-badge {cls}'>{safe}</span>"


def render_badges(items: list[str], kind: str) -> None:
    if not items:
        st.markdown(badge_html("None", "gray"), unsafe_allow_html=True)
        return
    st.markdown("".join(badge_html(item, kind) for item in items), unsafe_allow_html=True)


def metric_card(label: str, value: str, delta: str = "") -> str:
    label_safe = str(label).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    value_safe = str(value).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    delta_html = f"<div class='tl-metric-delta'>{str(delta).replace('&','&amp;').replace('<','&lt;').replace('>','&gt;')}</div>" if delta else ""
    return (
        "<div class='tl-metric-card'>"
        f"<div class='tl-metric-label'>{label_safe}</div>"
        f"<div class='tl-metric-value'>{value_safe}</div>"
        f"{delta_html}"
        "</div>"
    )


def section_header(title: str, subtitle: str = "") -> None:
    sub_html = f"<p>{subtitle}</p>" if subtitle else ""
    st.markdown(
        f"<div class='tl-section-header'><h2>{title}</h2>{sub_html}</div>",
        unsafe_allow_html=True,
    )


def page_intro(title: str, subtitle: str, badges: list[str] | None = None) -> None:
    badges_html = ""
    if badges:
        badges_html = "<div class='tl-hero-badges'>" + "".join(
            f"<span class='tl-hero-badge'>{b}</span>" for b in badges
        ) + "</div>"
    st.markdown(
        f"""
<div class="tl-hero">
  <h1>{title}</h1>
  <p>{subtitle}</p>
  {badges_html}
</div>
""",
        unsafe_allow_html=True,
    )


def source_badge_for_candidate(candidate: dict[str, Any], mode: str) -> tuple[str, str]:
    stype = (candidate.get("source_type") or "").lower()
    if stype == "uploaded_pdf":
        return ("Uploaded PDF", "blue")
    if stype == "kaggle_dataset":
        return ("Kaggle Dataset", "amber")
    src = str(candidate.get("source", "")).lower()
    if "kaggle" in src:
        return ("Kaggle Dataset", "amber")
    if "upload" in src:
        return ("Uploaded PDF", "blue")
    if mode == "mock":
        return ("Built-in Mock", "gray")
    if mode in {"team", "fastapi"}:
        return ("Team DB", "indigo")
    return ("Unknown", "gray")


def difficulty_badge(difficulty: str) -> str:
    d = (difficulty or "").lower()
    if d == "easy":
        return badge_html("Easy", "green")
    if d == "medium":
        return badge_html("Medium", "amber")
    if d == "hard":
        return badge_html("Hard", "red")
    return badge_html(difficulty or "Medium", "gray")


def candidate_label(candidate: dict[str, Any]) -> str:
    return f"#{candidate.get('rank', '-')} {candidate.get('name', 'Unknown')} ({candidate.get('overall_score', 0)}%)"


def get_job_by_id(job_id: str | None, jobs: list[dict[str, Any]]) -> dict[str, Any] | None:
    return get_job(job_id, jobs)
