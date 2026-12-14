"""
HR Dashboard & Interview Prep Assistant - Streamlit Application.

Run:
    streamlit run app.py
"""

from __future__ import annotations

import os
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from api_client import (
    USE_MOCK_DATA,
    APIClientError,
    create_job,
    get_bias_report,
    get_candidates,
    get_data_source_mode,
    get_dataset_status,
    get_jobs,
    get_sample_job_description,
    load_kaggle_candidates,
    set_data_source_mode,
    upload_resumes,
)
from interview_generator import generate_job_description
from export_utils import (
    export_rankings_csv,
    generate_bias_report_pdf,
    generate_candidate_score_pdf,
    generate_interview_kit_pdf,
)
from interview_generator import generate_interview_kit

st.set_page_config(
    page_title="HR Dashboard & Interview Prep Assistant",
    page_icon="HR",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container { padding-top: 1.2rem; padding-bottom: 2rem; }
    .app-title { font-size: 1.8rem; font-weight: 700; color: #0f172a; margin-bottom: 0.1rem; }
    .app-subtitle { color: #475569; margin-bottom: 1rem; font-size: 0.95rem; }
    .metric-card { background: #ffffff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 1rem 1.1rem; box-shadow: 0 1px 2px rgba(15,23,42,0.04); min-height: 96px; }
    .metric-label { color: #64748b; font-size: 0.78rem; font-weight: 600; text-transform: uppercase; letter-spacing: .03em; }
    .metric-value { color: #0f172a; font-size: 1.8rem; font-weight: 700; line-height: 1.2; margin-top: 0.25rem; }
    .metric-delta { color: #475569; font-size: 0.78rem; margin-top: 0.25rem; }
    .badge { display:inline-block; padding:0.2rem 0.6rem; border-radius:999px; font-size:0.75rem; font-weight:600; margin:0.15rem 0.25rem 0.15rem 0; border:1px solid transparent; white-space:nowrap; }
    .badge-green { background:#dcfce7; color:#166534; border-color:#86efac; }
    .badge-red { background:#fee2e2; color:#991b1b; border-color:#fca5a5; }
    .badge-amber { background:#fef3c7; color:#92400e; border-color:#fcd34d; }
    .badge-blue { background:#dbeafe; color:#1e40af; border-color:#93c5fd; }
    .badge-gray { background:#f1f5f9; color:#334155; border-color:#cbd5e1; }
    .small-note { color:#64748b; font-size:0.85rem; }
    .question-card { background:#fcfcfd; border:1px solid #e5e7eb; border-radius:10px; padding:0.9rem; margin-bottom:0.75rem; }
    .q-meta { color:#475569; font-size:0.8rem; margin-bottom:0.25rem; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

NAV_ITEMS = [
    "1. Create Job & Bulk Upload",
    "2. Candidate Rankings",
    "3. Candidate Profile & Interview Kit",
    "4. Bias Check & Fairness Report",
]
ROLE_ALLOWED_NAV = {
    "HR Recruiter": NAV_ITEMS,
    "Hiring Manager": NAV_ITEMS[1:],
    "Admin": NAV_ITEMS,
}


def _init_state() -> None:
    defaults = {
        "jobs_cache": [],
        "selected_job_id": None,
        "selected_candidate_id": None,
        "interview_kits": {},
        "bias_reports": {},
        "last_upload_result": None,
        "data_source_mode": get_data_source_mode(),  # follows DATA_SOURCE_MODE (.env)
        "dataset_status": None,
        "last_dataset_load": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
    # Keep api_client mode in sync with session state.
    set_data_source_mode(st.session_state.get("data_source_mode", "mock"))


def _badge(text: str, kind: str = "gray") -> str:
    cls = {"green": "badge-green", "red": "badge-red", "amber": "badge-amber", "blue": "badge-blue", "gray": "badge-gray"}.get(kind, "badge-gray")
    safe = str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return f"<span class='badge {cls}'>{safe}</span>"


def _render_badges(items: list[str], kind: str) -> None:
    if not items:
        st.markdown(_badge("None", "gray"), unsafe_allow_html=True)
        return
    st.markdown("".join(_badge(item, kind) for item in items), unsafe_allow_html=True)


def _metric_card(label: str, value: str, delta: str = "") -> str:
    delta_html = f"<div class='metric-delta'>{delta}</div>" if delta else ""
    return f"<div class='metric-card'><div class='metric-label'>{label}</div><div class='metric-value'>{value}</div>{delta_html}</div>"


def _get_jobs_cached(force_refresh: bool = False) -> list[dict[str, Any]]:
    if force_refresh or not st.session_state["jobs_cache"]:
        try:
            st.session_state["jobs_cache"] = get_jobs()
            st.session_state["api_error"] = None
        except APIClientError as exc:
            st.session_state["jobs_cache"] = []
            st.session_state["api_error"] = str(exc)
    return st.session_state["jobs_cache"]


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
    # Reset selected job to first available in this mode.
    jobs = st.session_state["jobs_cache"]
    st.session_state["selected_job_id"] = jobs[0]["job_id"] if jobs else None


def _source_badge_for_candidate(candidate: dict[str, Any]) -> tuple[str, str]:
    stype = (candidate.get("source_type") or "").lower()
    if stype == "uploaded_pdf":
        return ("Uploaded PDF", "blue")
    if stype == "kaggle_dataset":
        return ("Kaggle Dataset", "amber")
    # Fallback inference
    src = str(candidate.get("source", "")).lower()
    if "kaggle" in src:
        return ("Kaggle Dataset", "amber")
    if "upload" in src:
        return ("Uploaded PDF", "blue")
    mode = get_data_source_mode()
    if mode == "mock":
        return ("Built-in Mock", "gray")
    return ("Unknown", "gray")


def _get_job(job_id: str, jobs: list[dict[str, Any]]) -> dict[str, Any] | None:
    for job in jobs:
        if job.get("job_id") == job_id:
            return job
    return None


def _candidate_label(candidate: dict[str, Any]) -> str:
    return f"#{candidate.get('rank', '-')} {candidate.get('name', 'Unknown')} ({candidate.get('overall_score', 0)}%)"


def _ensure_selected_job(jobs: list[dict[str, Any]]) -> str | None:
    if not jobs:
        st.session_state["selected_job_id"] = None
        return None
    valid_ids = [j["job_id"] for j in jobs]
    if st.session_state["selected_job_id"] not in valid_ids:
        st.session_state["selected_job_id"] = valid_ids[0]
    return st.session_state["selected_job_id"]


def _difficulty_badge(difficulty: str) -> str:
    d = (difficulty or "").lower()
    if d == "easy":
        return _badge("Easy", "green")
    if d == "medium":
        return _badge("Medium", "amber")
    if d == "hard":
        return _badge("Hard", "red")
    return _badge(difficulty or "Medium", "gray")


def _rank_shift_display(shift: Any) -> str:
    try:
        val = int(shift)
    except Exception:
        return str(shift)
    return f"+{val}" if val > 0 else str(val)


def _filter_candidates(
    candidates: list[dict[str, Any]],
    min_score: int,
    min_exp: float,
    skill_query: str,
    hide_duplicates: bool,
    category_filter: str = "All",
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    q = (skill_query or "").strip().lower()
    for c in candidates:
        if c.get("overall_score", 0) < min_score:
            continue
        if float(c.get("years_experience", 0) or 0) < float(min_exp):
            continue
        if hide_duplicates and c.get("duplicate_flag"):
            continue
        if category_filter and category_filter != "All":
            cand_cat = str(c.get("dataset_category_display") or c.get("dataset_category") or c.get("category") or "Uncategorized")
            if cand_cat != category_filter:
                continue
        if q:
            hay = " ".join((c.get("matched_skills") or []) + (c.get("missing_skills") or [])).lower()
            hay += " " + str(c.get("name", "")).lower() + " " + str(c.get("dataset_category_display", "")).lower()
            if q not in hay:
                continue
        out.append(c)
    return out

def _load_dataset_status_cached(force: bool = False) -> dict[str, Any]:
    if force or st.session_state.get("dataset_status") is None:
        st.session_state["dataset_status"] = get_dataset_status()
    return st.session_state["dataset_status"]


def render_create_job_and_upload(role: str, jobs: list[dict[str, Any]], selected_job: dict[str, Any] | None) -> None:
    st.subheader("Create Job & Bulk Upload")
    st.caption("HR/Admin can create job postings, upload resumes in bulk, or load real Kaggle dataset resumes for testing.")

    if role not in {"HR Recruiter", "Admin"}:
        st.warning("This page is available to HR Recruiter and Admin roles only.")
        return

    left, right = st.columns([1.05, 1])

    with left:
        st.markdown("#### Create New Job")
        sample_jd = get_sample_job_description()
        if st.button("Use sample JD: Junior AI / ML Engineer (0-1 Year, Bengaluru)", use_container_width=True):
            st.session_state["jd_title_prefill"] = "Junior AI / ML Engineer"
            st.session_state["jd_dept_prefill"] = "AI & Data Science"
            st.session_state["jd_loc_prefill"] = "Bengaluru, India"
            st.session_state["jd_exp_prefill"] = "0-2 years"
            st.session_state["jd_skills_prefill"] = "Python, Machine Learning, SQL, Pandas, NumPy, NLP, Git, Communication, LangChain"
            st.session_state["jd_desc_prefill"] = sample_jd
            st.session_state["jd_form_version"] = st.session_state.get("jd_form_version", 0) + 1
            st.rerun()

        # Show confirmation banner after rerun when a job was just created.
        created_msg = st.session_state.pop("job_created_msg", None)
        if created_msg:
            st.success(created_msg)

        form_version = st.session_state.get("jd_form_version", 0)
        with st.form(f"create_job_form_{form_version}", clear_on_submit=False):
            title = st.text_input("Job Title *", value=st.session_state.get("jd_title_prefill", ""), placeholder="e.g., AI Engineer")
            department = st.text_input("Department", value=st.session_state.get("jd_dept_prefill", ""), placeholder="e.g., Product Engineering")
            location = st.text_input("Location", value=st.session_state.get("jd_loc_prefill", ""), placeholder="e.g., Bengaluru, India (Hybrid)")
            exp_options = ["0-2 years", "1-4 years", "2-5 years", "3-6 years", "5+ years"]
            exp_default = st.session_state.get("jd_exp_prefill", "0-2 years")
            exp_index = exp_options.index(exp_default) if exp_default in exp_options else 0
            experience_level = st.selectbox("Experience Level *", exp_options, index=exp_index)
            required_skills_raw = st.text_input("Required Skills (comma-separated) *", value=st.session_state.get("jd_skills_prefill", ""), placeholder="Python, LLMs, SQL, AWS")
            description = st.text_area("Job Description *", value=st.session_state.get("jd_desc_prefill", ""), height=220, placeholder="Paste the job description here, or click 'Auto-Generate JD' below...")
            jd_file = st.file_uploader("Or upload JD file (.txt/.md)", type=["txt", "md"], key=f"jd_upload_{form_version}")

            b1, b2 = st.columns(2)
            with b1:
                generate_jd_clicked = st.form_submit_button("✨ Auto-Generate JD from Title & Experience", use_container_width=True)
            with b2:
                submitted = st.form_submit_button("Create Job", type="primary", use_container_width=True)

        # Persist latest typed values so they survive reruns (e.g., after JD generation).
        if generate_jd_clicked or submitted:
            st.session_state["jd_title_prefill"] = title
            st.session_state["jd_dept_prefill"] = department
            st.session_state["jd_loc_prefill"] = location
            st.session_state["jd_exp_prefill"] = experience_level
            st.session_state["jd_skills_prefill"] = required_skills_raw
            st.session_state["jd_desc_prefill"] = description

        if generate_jd_clicked:
            if not title.strip():
                st.error("Enter a Job Title first so the JD can be generated.")
            else:
                skills = [s.strip() for s in required_skills_raw.split(",") if s.strip()]
                with st.spinner("Generating job description..."):
                    result = generate_job_description(
                        {
                            "title": title.strip(),
                            "department": department.strip() or "General",
                            "location": location.strip() or "Remote",
                            "experience_level": experience_level,
                            "required_skills": skills,
                        }
                    )
                st.session_state["jd_desc_prefill"] = result.get("description", "")
                st.session_state["jd_form_version"] = form_version + 1
                source = result.get("source", "template")
                if source == "llm":
                    st.success(f"Job description generated with AI ({result.get('provider', 'llm')}). Review and edit if needed, then click Create Job.")
                else:
                    st.success("Job description generated from a professional template (no LLM API key configured). Review and edit if needed, then click Create Job.")
                st.rerun()

        if submitted:
            jd_text = description.strip()
            if jd_file is not None and not jd_text:
                try:
                    jd_text = jd_file.read().decode("utf-8", errors="ignore")
                except Exception:
                    jd_text = ""
            skills = [s.strip() for s in required_skills_raw.split(",") if s.strip()]
            if not title.strip() or not skills or not jd_text:
                st.error("Please provide Job Title, Required Skills, and Job Description (text/file, or use Auto-Generate JD).")
            else:
                payload = {
                    "title": title.strip(),
                    "department": department.strip() or "General",
                    "location": location.strip() or "Remote",
                    "experience_level": experience_level,
                    "required_skills": skills,
                    "description": jd_text,
                }
                try:
                    created = create_job(payload)
                    st.session_state["jobs_cache"] = get_jobs()
                    st.session_state["selected_job_id"] = created.get("job_id")
                    st.session_state["api_error"] = None
                    st.session_state["job_created_msg"] = (
                        f"Job created and selected: {created.get('title')} ({created.get('job_id')}). "
                        f"You can now upload resumes or load Kaggle dataset candidates for this job."
                    )
                    # Clear form for next job creation but keep the new job selected.
                    st.session_state["jd_title_prefill"] = ""
                    st.session_state["jd_dept_prefill"] = ""
                    st.session_state["jd_loc_prefill"] = ""
                    st.session_state["jd_exp_prefill"] = "0-2 years"
                    st.session_state["jd_skills_prefill"] = ""
                    st.session_state["jd_desc_prefill"] = ""
                    st.session_state["jd_form_version"] = form_version + 1
                    st.rerun()
                except APIClientError as exc:
                    st.error("Backend request failed while creating the job.")
                    st.caption(str(exc))

    with right:
        st.markdown("#### Bulk Resume Upload")
        if not selected_job:
            st.info("Create or select a job to upload resumes.")
            return
        st.markdown(f"**Selected job:** {selected_job.get('title')} ({selected_job.get('job_id')})")
        files = st.file_uploader(
            "Upload resumes (PDF/DOCX/TXT/MD, or scanned PNG/JPG/TIFF) - supports bulk files",
            type=["pdf", "docx", "txt", "md", "png", "jpg", "jpeg", "tif", "tiff", "bmp", "webp"],
            accept_multiple_files=True,
            key="resume_upload_files",
        )
        if get_data_source_mode() in {"team", "fastapi"}:
            st.caption("Team mode: files go through the full pipeline (OCR for scans and images, screening, interview questions).")
        else:
            st.caption("Mock/Kaggle mode: OCR is simulated. Switch to Live Team Backend for real OCR. "
                       "Tip: include 'scan'/'ocr' in filename to simulate OCR path; include 'corrupt'/'error' to simulate a failed parse.")

        if st.button("Process Uploaded Resumes", type="primary", use_container_width=True, disabled=not files):
            progress_bar = st.progress(0)
            status_box = st.empty()
            table_placeholder = st.empty()
            rows: list[dict[str, Any]] = []

            def on_progress(done: int, total: int, row: dict[str, Any]) -> None:
                rows.append(row)
                pct = int((done / max(total, 1)) * 100)
                progress_bar.progress(pct)
                status_box.info(f"Processing {done}/{total}: {row['filename']}")
                table_placeholder.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

            try:
                result = upload_resumes(selected_job["job_id"], files, progress_callback=on_progress)
                st.session_state["last_upload_result"] = result
                progress_bar.progress(100)
                status_box.success(
                    f"Batch complete: {result.get('success', 0)} success, {result.get('failed', 0)} failed out of {result.get('total_files', 0)}."
                )
            except APIClientError as exc:
                status_box.error("Backend request failed while uploading resumes.")
                st.caption(str(exc))

        last = st.session_state.get("last_upload_result")
        if last and last.get("job_id") == selected_job.get("job_id"):
            st.markdown("#### Last Upload Batch Status")
            st.dataframe(pd.DataFrame(last.get("results", [])), use_container_width=True, hide_index=True)

        st.markdown("---")
        st.markdown("#### Load from Kaggle Dataset")
        status = _load_dataset_status_cached()
        csv_ok = status.get("csv_available")
        pdf_ok = bool(status.get("pdf_categories"))
        if not csv_ok and not pdf_ok:
            st.warning("No Kaggle dataset found. Place `Resume/Resume.csv` (and optional `Resume/data/` PDFs) in the workspace.")
            if status.get("csv_error"):
                st.caption(f"CSV load note: {status.get('csv_error')}")
            return

        source_options = []
        if csv_ok:
            source_options.append("CSV (Resume.csv)")
        if pdf_ok:
            source_options.append("Local PDF folders (data/<Category>)")
        source_choice = st.radio("Dataset source", source_options, horizontal=True)
        source_kind = "pdf" if source_choice.startswith("Local PDF") else "csv"

        categories: list[dict[str, Any]] = status.get("pdf_categories", []) if source_kind == "pdf" else status.get("csv_categories", [])
        if not categories:
            st.info("No categories available for the selected dataset source.")
            return

        cat_labels = {c["category"]: f"{c['category']} ({c['count']})" for c in categories}
        category = st.selectbox("Kaggle category", options=list(cat_labels.keys()), format_func=lambda k: cat_labels[k])
        limit = st.slider("Number of resumes to import", min_value=5, max_value=50, value=10, step=5)
        st.caption("Resumes are parsed and scored against the active Job Description (keyword/semantic matching).")

        if st.button("Load & Score Resumes", type="primary", use_container_width=True):
            if get_data_source_mode() != "kaggle":
                _refresh_jobs_for_mode("kaggle")

            active_job = _get_job(st.session_state.get("selected_job_id"), st.session_state.get("jobs_cache", [])) or selected_job
            if not active_job:
                st.error("No active job available. Create/select a job first.")
                return
            with st.spinner(f"Loading {limit} resumes from {category} and scoring against JD..."):
                loaded = load_kaggle_candidates(active_job, category=category, limit=limit, source_kind=source_kind)
            st.session_state["last_dataset_load"] = {
                "job_id": active_job.get("job_id"),
                "category": category,
                "count": len(loaded),
                "source_kind": source_kind,
                "job_title": active_job.get("title"),
            }
            if loaded:
                st.success(f"Loaded and scored {len(loaded)} resumes from '{category}' for {active_job.get('title')}. Open Candidate Rankings to view results.")
                st.rerun()
            else:
                st.warning("No resumes were loaded for the selected category/source.")

def render_candidate_rankings(role: str, selected_job: dict[str, Any], candidates: list[dict[str, Any]]) -> None:
    st.subheader("Candidate Rankings")
    if not selected_job:
        st.info("Select a job from the sidebar to view candidate rankings.")
        return

    st.caption(f"Role: **{role}** | Job: **{selected_job.get('title')}** ({selected_job.get('job_id')})")
    mode = get_data_source_mode()
    mode_label = {"mock": "Built-in Mock Data", "kaggle": "Kaggle Dataset / Local Files", "fastapi": "Live Team Backend/DB", "team": "Live Team Backend/DB"}.get(mode, mode)
    st.caption(f"Data source: **{mode_label}**")

    top = candidates
    total = len(top)
    avg_score = round(sum(c.get("overall_score", 0) for c in top) / total, 1) if total else 0.0
    shortlisted = sum(1 for c in top if c.get("overall_score", 0) > 75)
    duplicates = sum(1 for c in top if c.get("duplicate_flag"))

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(_metric_card("Total Applicants", str(total), "All resumes for this job"), unsafe_allow_html=True)
    c2.markdown(_metric_card("Average Match Score", f"{avg_score}%", "Across all candidates"), unsafe_allow_html=True)
    c3.markdown(_metric_card("Shortlisted (>75%)", str(shortlisted), "Recommended for next round"), unsafe_allow_html=True)
    c4.markdown(_metric_card("Duplicates Flagged", str(duplicates), "Potential duplicate resumes"), unsafe_allow_html=True)

    st.markdown("#### Filters")
    categories = sorted({str(c.get("dataset_category_display") or c.get("dataset_category") or "Uncategorized") for c in candidates})
    f1, f2, f3, f4, f5 = st.columns([1, 1, 1, 1, 1])
    with f1:
        min_score = st.slider("Minimum Match Score", 0, 100, 0, 1)
    with f2:
        min_exp = st.number_input("Minimum Experience (years)", min_value=0.0, max_value=30.0, value=0.0, step=0.5)
    with f3:
        skill_query = st.text_input("Skill search", placeholder="e.g., Python, SQL")
    with f4:
        category_filter = st.selectbox("Category / Domain", options=["All"] + categories)
    with f5:
        hide_duplicates = st.checkbox("Hide Duplicates", value=False)

    filtered = _filter_candidates(
        candidates,
        min_score=min_score,
        min_exp=min_exp,
        skill_query=skill_query,
        hide_duplicates=hide_duplicates,
        category_filter=category_filter,
    )
    st.caption(f"Showing {len(filtered)} of {len(candidates)} candidates")

    rows = []
    for c in filtered:
        scores = c.get("section_scores", {}) or {}
        source_label, _ = _source_badge_for_candidate(c)
        rows.append({
            "Rank": c.get("rank"),
            "Name": c.get("name"),
            "Source": source_label,
            "Category": c.get("dataset_category_display") or c.get("dataset_category") or "N/A",
            "Overall Score": c.get("overall_score"),
            "Skills Score": scores.get("skills"),
            "Experience Score": scores.get("experience"),
            "Education Score": scores.get("education"),
            "Years Exp.": c.get("years_experience"),
            "Matched Skills": len(c.get("matched_skills", []) or []),
            "Missing Skills": len(c.get("missing_skills", []) or []),
            "Duplicate": "Yes" if c.get("duplicate_flag") else "No",
            "Candidate ID": c.get("candidate_id"),
        })
    df = pd.DataFrame(rows)

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Overall Score": st.column_config.ProgressColumn("Overall Score", min_value=0, max_value=100, format="%d%%"),
            "Skills Score": st.column_config.ProgressColumn("Skills Score", min_value=0, max_value=100, format="%d%%"),
            "Experience Score": st.column_config.ProgressColumn("Experience Score", min_value=0, max_value=100, format="%d%%"),
            "Education Score": st.column_config.ProgressColumn("Education Score", min_value=0, max_value=100, format="%d%%"),
        },
    )

    # Duplicate warning badges (visible callout list)
    dupes = [c for c in filtered if c.get("duplicate_flag")]
    if dupes:
        st.markdown("#### Duplicate Warning Badges")
        for c in dupes:
            ref = f" (duplicate of {c.get('duplicate_of')})" if c.get("duplicate_of") else ""
            st.markdown(_badge(f"{c.get('name')} - Duplicate{ref}", "amber"), unsafe_allow_html=True)

    csv_bytes = export_rankings_csv(filtered)
    st.download_button(
        "Export Shortlist to CSV",
        data=csv_bytes,
        file_name=f"candidate_rankings_{selected_job.get('job_id','job')}.csv",
        mime="text/csv",
        use_container_width=False,
    )
def render_candidate_profile_and_interview_kit(selected_job: dict[str, Any], candidates: list[dict[str, Any]]) -> None:
    st.subheader("Candidate Profile & Interview Kit")
    if not selected_job:
        st.info("Select a job from the sidebar.")
        return
    if not candidates:
        st.info("No candidates available for this job yet. Load Kaggle resumes or upload PDFs in Tab 1.")
        return

    candidate_ids = [c["candidate_id"] for c in candidates]
    default_id = st.session_state.get("selected_candidate_id")
    if default_id not in candidate_ids:
        default_id = candidate_ids[0]
    selected_id = st.selectbox(
        "Select candidate",
        options=candidate_ids,
        index=candidate_ids.index(default_id),
        format_func=lambda cid: _candidate_label(next(c for c in candidates if c["candidate_id"] == cid)),
    )
    st.session_state["selected_candidate_id"] = selected_id
    candidate = next(c for c in candidates if c["candidate_id"] == selected_id)

    top_left, top_right = st.columns([1.2, 1])
    with top_left:
        st.markdown(f"### {candidate.get('name')}")
        source_label, source_kind = _source_badge_for_candidate(candidate)
        st.markdown(_badge(f"Source: {source_label}", source_kind), unsafe_allow_html=True)
        if candidate.get("dataset_category_display") or candidate.get("dataset_category"):
            st.markdown(_badge(f"Category: {candidate.get('dataset_category_display') or candidate.get('dataset_category')}", "gray"), unsafe_allow_html=True)
        st.markdown(
            f"**Candidate ID:** {candidate.get('candidate_id')}  \n"
            f"**Email:** {candidate.get('email', 'N/A')}  \n"
            f"**Location:** {candidate.get('location', 'N/A')}  \n"
            f"**Experience:** {candidate.get('years_experience', 'N/A')} years  \n"
            f"**Education:** {candidate.get('education_details') or candidate.get('education', 'N/A')}"
        )
        if candidate.get("parse_error"):
            st.markdown(_badge(f"Unreadable resume: {candidate['parse_error']}", "red"), unsafe_allow_html=True)
        elif str(candidate.get("input_source", "")).startswith("ocr"):
            ocr = candidate.get("ocr") or {}
            conf = ocr.get("confidence")
            st.markdown(_badge(f"Text from OCR ({ocr.get('engine', 'ocr')}" + (f", {conf}% confidence)" if conf is not None else ")"), "amber"), unsafe_allow_html=True)
        if candidate.get("duplicate_flag"):
            ref = candidate.get("duplicate_of") or "another candidate"
            st.markdown(_badge(f"Duplicate Warning: possible duplicate of {ref}", "amber"), unsafe_allow_html=True)
        st.markdown("**Resume summary (parsed/extracted)**")
        st.write(candidate.get("resume_summary", "No summary available."))
        with st.expander("View extracted resume text (used for question generation)"):
            text = candidate.get("resume_text") or candidate.get("resume_summary") or ""
            st.text_area("Resume text", value=text[:8000], height=220, label_visibility="collapsed")

    with top_right:
        score = candidate.get("overall_score", 0)
        st.markdown(_metric_card("Overall Match Score", f"{score}%", f"Rank #{candidate.get('rank', '-')} for {selected_job.get('title')}"), unsafe_allow_html=True)
        pdf_bytes = generate_candidate_score_pdf(selected_job, candidate)
        st.download_button(
            "Download Candidate Score Report (PDF)",
            data=pdf_bytes,
            file_name=f"candidate_score_{candidate.get('candidate_id')}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )

    st.markdown("#### Section-wise Score Breakdown")
    scores = candidate.get("section_scores", {}) or {}
    fig = go.Figure()
    categories = ["Skills", "Experience", "Education"]
    values = [scores.get("skills", 0), scores.get("experience", 0), scores.get("education", 0)]
    fig.add_trace(go.Bar(
        x=values,
        y=categories,
        orientation="h",
        marker_color=["#2563eb", "#7c3aed", "#0f766e"],
        text=[f"{v}%" for v in values],
        textposition="outside",
    ))
    fig.update_layout(
        xaxis=dict(range=[0, 100], title="Score (%)"),
        yaxis=dict(title=""),
        height=260,
        margin=dict(l=10, r=20, t=10, b=10),
    )
    st.plotly_chart(fig, use_container_width=True)

    s1, s2 = st.columns(2)
    with s1:
        st.markdown("#### Matched Skills")
        _render_badges(candidate.get("matched_skills", []) or [], "green")
    with s2:
        st.markdown("#### Missing Skills / Skill-Gap Report")
        _render_badges(candidate.get("missing_skills", []) or [], "red")

    st.markdown("#### Upskilling Recommendations")
    recs = candidate.get("upskilling_recommendations", []) or []
    if recs:
        for rec in recs:
            st.markdown(f"- {rec}")
    else:
        st.markdown(_badge("No recommendations - strong fit", "green"), unsafe_allow_html=True)

    if candidate.get("projects"):
        st.markdown("#### Candidate Projects (used for deep-dive questions)")
        for p in candidate.get("projects", []):
            st.markdown(f"- {p}")

    st.markdown("---")
    st.markdown("### Interview Question Generator")
    st.caption("Generates a tailored interview kit grounded in the Job Description and the candidate's skill gaps/projects.")

    kit_key = f"{selected_job.get('job_id')}:{candidate.get('candidate_id')}"
    gen_col, info_col = st.columns([1, 2])
    with gen_col:
        if st.button("Generate Tailored Interview Kit", type="primary", use_container_width=True):
            with st.spinner("Generating interview kit..."):
                kit = generate_interview_kit(selected_job, candidate)
                st.session_state["interview_kits"][kit_key] = kit
            st.success("Interview kit generated.")
    with info_col:
        st.markdown(
            _badge("Grounded in JD + skill gaps + projects", "blue")
            + _badge("Includes evaluation key points", "gray"),
            unsafe_allow_html=True,
        )

    # In team mode the pipeline already generated a kit with the same agent; show it
    # until the recruiter regenerates one.
    kit = st.session_state["interview_kits"].get(kit_key) or candidate.get("interview_kit")
    if kit:
        st.markdown(
            f"**Source:** {kit.get('source', 'N/A')} ({kit.get('provider', 'N/A')})"
            + (f" | **Model:** {kit.get('model')}" if kit.get('model') else "")
            + f"  \n**Generated at:** {kit.get('generated_at', 'N/A')}"
        )
        sections = kit.get("sections", {}) or {}
        section_map = [
            ("technical", "Technical (Skill-Gap Focused)"),
            ("project_deep_dive", "Project Deep-Dive"),
            ("behavioral", "Behavioural"),
        ]
        for key, title in section_map:
            st.markdown(f"#### {title}")
            questions = sections.get(key, []) or []
            for i, q in enumerate(questions, start=1):
                st.markdown(
                    "<div class='question-card'>"
                    f"<div class='q-meta'><strong>Q{i}.</strong> {_difficulty_badge(q.get('difficulty','Medium'))} "
                    f"&nbsp; <span class='small-note'>Focus: {q.get('focus_area','N/A')}</span></div>"
                    f"<div><strong>{q.get('question','')}</strong></div>"
                    "</div>",
                    unsafe_allow_html=True,
                )
                with st.expander("Interviewer evaluation key points", expanded=False):
                    for point in q.get("evaluation_key_points", []) or []:
                        st.markdown(f"- {point}")

        pdf_bytes = generate_interview_kit_pdf(selected_job, candidate, kit)
        st.download_button(
            "Download Interview Kit (PDF)",
            data=pdf_bytes,
            file_name=f"interview_kit_{candidate.get('candidate_id')}.pdf",
            mime="application/pdf",
            use_container_width=False,
        )

def render_bias_check_report(selected_job: dict[str, Any], candidates: list[dict[str, Any]]) -> None:
    st.subheader("Bias Check & Fairness Report")
    if not selected_job:
        st.info("Select a job from the sidebar.")
        return

    st.caption("Runs an identity-masked comparison to detect rank shifts when personal identifiers are hidden.")
    if candidates:
        st.caption(f"Active candidate pool: **{len(candidates)}** candidates (includes Kaggle dataset / uploaded candidates when selected).")
    else:
        st.warning("No candidates loaded for this job yet. Load a dataset or upload resumes first.")

    if st.button("Run Identity-Masked Bias Check", type="primary"):
        with st.spinner("Running identity-masked ranking comparison..."):
            try:
                report = get_bias_report(selected_job["job_id"])
                st.session_state["bias_reports"][selected_job["job_id"]] = report
                st.success("Bias check completed.")
            except APIClientError as exc:
                st.error("Backend request failed while generating bias report.")
                st.caption(str(exc))

    report = st.session_state["bias_reports"].get(selected_job["job_id"])
    if not report:
        st.info("No bias report generated yet. Click the button above to run the check.")
        return

    rows = report.get("rows", []) or []
    total = len(rows)
    changed = sum(1 for r in rows if int(r.get("rank_shift", 0) or 0) != 0)
    avg_abs_shift = round(sum(abs(int(r.get("rank_shift", 0) or 0)) for r in rows) / total, 2) if total else 0.0

    m1, m2, m3, m4 = st.columns(4)
    m1.markdown(_metric_card("Fairness Score", f"{report.get('fairness_score', 0)} / 100", "Higher is better"), unsafe_allow_html=True)
    m2.markdown(_metric_card("Candidates Compared", str(total), "Original vs masked ranking"), unsafe_allow_html=True)
    m3.markdown(_metric_card("Rank Changes", str(changed), "Candidates with rank shift"), unsafe_allow_html=True)
    m4.markdown(_metric_card("Avg Abs. Rank Shift", str(avg_abs_shift), "Lower indicates more stability"), unsafe_allow_html=True)

    st.markdown("#### Methodology")
    st.write(report.get("methodology", "N/A"))
    st.markdown("#### Fairness Summary")
    st.write(report.get("summary", "N/A"))

    df = pd.DataFrame([
        {
            "Candidate": r.get("name"),
            "Candidate ID": r.get("candidate_id"),
            "Original Rank": r.get("original_rank"),
            "Masked Rank (Name/Gender/College Hidden)": r.get("masked_rank"),
            "Rank Shift": _rank_shift_display(r.get("rank_shift", 0)),
            "Overall Score": r.get("overall_score"),
            "Notes": r.get("notes", ""),
        }
        for r in rows
    ])

    # Style rank shift for quick visual scanning.
    def _style_shift(val: str) -> str:
        try:
            n = int(str(val).replace("+", ""))
        except Exception:
            return ""
        if n > 0:
            return "color: #166534; font-weight: 700; background-color: #dcfce7;"
        if n < 0:
            return "color: #991b1b; font-weight: 700; background-color: #fee2e2;"
        return "color: #334155;"

    if not df.empty:
        styled = df.style.map(_style_shift, subset=["Rank Shift"])
        st.dataframe(styled, use_container_width=True, hide_index=True)
    else:
        st.info("No rows in bias report for this job.")

    # Context: show which fields were masked (for transparency)
    with st.expander("What was masked in this check?"):
        st.markdown(
            "- Candidate name\n"
            "- Gendered pronouns / gender markers (when present)\n"
            "- College / university name\n"
            "- Location and email domain\n"
            "- Other personal identifiers (if configured in backend)"
        )
        st.caption("This demo uses mock masked-rank data. In production, the backend should return both rank sets for the same candidate pool.")

    pdf_bytes = generate_bias_report_pdf(selected_job, report)
    st.download_button(
        "Export Bias Report (PDF)",
        data=pdf_bytes,
        file_name=f"bias_report_{selected_job.get('job_id')}.pdf",
        mime="application/pdf",
    )


def main() -> None:
    _init_state()
    st.markdown('<div class="app-title">HR Dashboard & Interview Prep Assistant</div>', unsafe_allow_html=True)
    st.markdown('<div class="app-subtitle">AI Resume Screener module for job setup, candidate ranking, interview kit generation, and fairness checks.</div>', unsafe_allow_html=True)

    with st.sidebar:
        st.header("Controls")
        role = st.selectbox("Role", ["HR Recruiter", "Hiring Manager", "Admin"])

        st.markdown("**Data Source Mode**")
        mode_options = {
            "1. Built-in Mock Data": "mock",
            "2. Kaggle Dataset (CSV / Local PDFs)": "kaggle",
            "3. Live Team Backend/DB": "team",
        }
        current_mode = st.session_state.get("data_source_mode", "mock")
        # Backward compat for old value
        if current_mode == "fastapi":
            current_mode = "team"
            st.session_state["data_source_mode"] = "team"
        reverse = {v: k for k, v in mode_options.items()}
        default_label = reverse.get(current_mode, "1. Built-in Mock Data")
        selected_label = st.radio(
            "Data Source Mode",
            options=list(mode_options.keys()),
            index=list(mode_options.keys()).index(default_label),
            label_visibility="collapsed",
        )
        selected_mode = mode_options[selected_label]
        if selected_mode != current_mode:
            _refresh_jobs_for_mode(selected_mode)
            st.rerun()

        if selected_mode == "kaggle":
            status = _load_dataset_status_cached()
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
            except APIClientError as exc:
                st.session_state["jobs_cache"] = []
                st.session_state["api_error"] = str(exc)
            st.session_state["dataset_status"] = None

        jobs = _get_jobs_cached()
        selected_job_id = _ensure_selected_job(jobs)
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
                st.info("No jobs available. Create one in Tab 1 (HR/Admin).")

        nav_options = ROLE_ALLOWED_NAV.get(role, NAV_ITEMS)
        nav = st.radio("Navigation", nav_options)

        st.divider()
        st.markdown("**Environment (optional)**")
        st.code("OPENAI_API_KEY / GROQ_API_KEY / GEMINI_API_KEY", language="text")

    jobs = st.session_state.get("jobs_cache", [])
    selected_job = _get_job(st.session_state.get("selected_job_id"), jobs) if jobs else None
    candidates = []
    if selected_job:
        try:
            candidates = get_candidates(selected_job["job_id"])
            st.session_state["api_error"] = None
        except APIClientError as exc:
            st.session_state["api_error"] = str(exc)
            st.error("FastAPI backend request failed. Check that the backend is running and API_BASE_URL is correct.")
            st.caption(str(exc))

    if nav == "1. Create Job & Bulk Upload":
        render_create_job_and_upload(role, jobs, selected_job)
    elif nav == "2. Candidate Rankings":
        render_candidate_rankings(role, selected_job, candidates)
    elif nav == "3. Candidate Profile & Interview Kit":
        render_candidate_profile_and_interview_kit(selected_job, candidates)
    elif nav == "4. Bias Check & Fairness Report":
        render_bias_check_report(selected_job, candidates)


if __name__ == "__main__":
    main()
