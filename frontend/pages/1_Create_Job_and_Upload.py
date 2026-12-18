"""
Page 1: Create Job & Upload Resumes
"""

from __future__ import annotations

import os
import sys
from typing import Any

import pandas as pd
import streamlit as st

_FRONTEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _FRONTEND_DIR not in sys.path:
    sys.path.insert(0, _FRONTEND_DIR)

from api_client import (  # noqa: E402
    APIClientError,
    create_job,
    get_data_source_mode,
    get_dataset_status,
    get_jobs,
    get_sample_job_description,
    load_kaggle_candidates,
    upload_resumes,
)
from interview_generator import generate_job_description  # noqa: E402
# Import shared UI helpers
_utils_dir = os.path.join(_FRONTEND_DIR, 'utils')
if _utils_dir not in sys.path:
    sys.path.insert(0, _utils_dir)
from ui_helpers import (  # noqa: E402
    apply_stripe_theme,
    get_job_by_id,
    init_state,
    metric_card,
    render_sidebar,
    section_header,
)

st.set_page_config(page_title="Create Job & Upload | TalentLens", page_icon="TL", layout="wide")
apply_stripe_theme()


def _refresh_jobs_after_create(created_job_id: str | None = None) -> None:
    try:
        st.session_state["jobs_cache"] = get_jobs()
        st.session_state["api_error"] = None
        if created_job_id:
            st.session_state["selected_job_id"] = created_job_id
        elif st.session_state.get("jobs_cache") and not st.session_state.get("selected_job_id"):
            st.session_state["selected_job_id"] = st.session_state["jobs_cache"][0]["job_id"]
    except APIClientError as exc:
        st.session_state["api_error"] = str(exc)


def _load_dataset_status_cached(force: bool = False) -> dict[str, Any]:
    if force or st.session_state.get("dataset_status") is None:
        st.session_state["dataset_status"] = get_dataset_status()
    return st.session_state["dataset_status"]


def render_page(role: str, selected_job: dict[str, Any] | None) -> None:
    section_header(
        "Create Job & Bulk Upload",
        "Set up a job posting, then add candidates by uploading resumes or loading a Kaggle dataset slice.",
    )

    if role not in {"HR Recruiter", "Admin"}:
        st.warning("This page is available to HR Recruiter and Admin roles only.")
        return

    mode = get_data_source_mode()
    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown(metric_card("Workflow Step", "1 of 4", "Job setup and candidate intake"), unsafe_allow_html=True)
    with m2:
        st.markdown(metric_card("Data Source", {"mock":"Mock","kaggle":"Kaggle","team":"Live DB","fastapi":"Live DB"}.get(mode, mode), "Current ingestion mode"), unsafe_allow_html=True)
    with m3:
        active = selected_job.get("title") if selected_job else "No active job"
        st.markdown(metric_card("Active Job", active[:28] + ("..." if len(active) > 28 else ""), (selected_job or {}).get("job_id", "Select/create a job")), unsafe_allow_html=True)

    st.markdown("")

    left, right = st.columns([1.05, 1.0], gap="large")

    # -------------------- Left: Create Job --------------------
    with left:
        st.markdown('<div class="tl-card"><div class="tl-card-title">Create a New Job Posting</div><div class="tl-card-sub">Provide role details and a JD. You can auto-generate a JD draft and edit it before saving.</div></div>', unsafe_allow_html=True)

        sample_jd = get_sample_job_description()
        if st.button("Use sample JD: Junior AI / ML Engineer (Bengaluru)", use_container_width=True):
            st.session_state["jd_title_prefill"] = "Junior AI / ML Engineer"
            st.session_state["jd_dept_prefill"] = "AI & Data Science"
            st.session_state["jd_loc_prefill"] = "Bengaluru, India"
            st.session_state["jd_exp_prefill"] = "0-2 years"
            st.session_state["jd_skills_prefill"] = "Python, Machine Learning, SQL, Pandas, NumPy, NLP, Git, Communication, LangChain"
            st.session_state["jd_desc_prefill"] = sample_jd
            st.session_state["jd_form_version"] = st.session_state.get("jd_form_version", 0) + 1
            st.rerun()

        created_msg = st.session_state.pop("job_created_msg", None)
        if created_msg:
            st.success(created_msg)

        form_version = st.session_state.get("jd_form_version", 0)
        with st.form(f"create_job_form_{form_version}", clear_on_submit=False):
            title = st.text_input("Job Title *", value=st.session_state.get("jd_title_prefill", ""), placeholder="e.g., AI Engineer")
            dept_loc = st.columns(2)
            with dept_loc[0]:
                department = st.text_input("Department", value=st.session_state.get("jd_dept_prefill", ""), placeholder="e.g., Product Engineering")
            with dept_loc[1]:
                location = st.text_input("Location", value=st.session_state.get("jd_loc_prefill", ""), placeholder="e.g., Bengaluru, India (Hybrid)")
            exp_options = ["0-2 years", "1-4 years", "2-5 years", "3-6 years", "5+ years"]
            exp_default = st.session_state.get("jd_exp_prefill", "0-2 years")
            exp_index = exp_options.index(exp_default) if exp_default in exp_options else 0
            experience_level = st.selectbox("Experience Level *", exp_options, index=exp_index)
            required_skills_raw = st.text_input(
                "Required Skills (comma-separated) *",
                value=st.session_state.get("jd_skills_prefill", ""),
                placeholder="Python, LLMs, SQL, AWS",
            )
            description = st.text_area(
                "Job Description *",
                value=st.session_state.get("jd_desc_prefill", ""),
                height=260,
                placeholder="Paste the job description here, or click 'Auto-Generate JD' below...",
            )
            jd_file = st.file_uploader("Or upload JD file (.txt/.md)", type=["txt", "md"], key=f"jd_upload_{form_version}")

            b1, b2 = st.columns(2)
            with b1:
                generate_jd_clicked = st.form_submit_button("Auto-Generate JD", use_container_width=True)
            with b2:
                submitted = st.form_submit_button("Create Job", type="primary", use_container_width=True)

        # Persist typed values across reruns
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
                    _refresh_jobs_after_create(created.get("job_id"))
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

    # -------------------- Right: Upload / Kaggle --------------------
    with right:
        st.markdown('<div class="tl-card"><div class="tl-card-title">Bulk Resume Upload</div><div class="tl-card-sub">Upload multiple resumes for the active job. Supports PDF, DOCX, TXT, MD, and image formats.</div></div>', unsafe_allow_html=True)
        if not selected_job:
            st.info("Create or select a job to upload resumes.")
        else:
            st.markdown(f"**Selected job:** {selected_job.get('title')} ({selected_job.get('job_id')})")
            files = st.file_uploader(
                "Upload resumes (PDF/DOCX/TXT/MD, or scanned PNG/JPG/TIFF)",
                type=["pdf", "docx", "txt", "md", "png", "jpg", "jpeg", "tif", "tiff", "bmp", "webp"],
                accept_multiple_files=True,
                key="resume_upload_files",
            )
            if mode in {"team", "fastapi"}:
                st.caption("Live mode: files go through the full pipeline (OCR for scans/images, screening, interview questions).")
            else:
                st.caption("Mock/Kaggle mode: OCR is simulated. Switch to Live Team Backend for real OCR. "
                           "Tip: include 'scan'/'ocr' in filename to simulate OCR path; include 'corrupt'/'error' to simulate a failed parse.")

            process = st.button("Process Uploaded Resumes", type="primary", use_container_width=True, disabled=not files)
            if process and files:
                progress_bar = st.progress(0)
                status_box = st.empty()
                table_placeholder = st.empty()
                rows: list[dict[str, Any]] = []

                def on_progress(done: int, total: int, row: dict[str, Any]) -> None:
                    rows.append(row)
                    pct = int((done / max(total, 1)) * 100)
                    progress_bar.progress(pct)
                    status_box.info(f"Processing {done}/{total}: {row.get('filename', '')}")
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
            if last and last.get("job_id") == (selected_job or {}).get("job_id"):
                with st.expander("Last Upload Batch Status", expanded=True):
                    st.dataframe(pd.DataFrame(last.get("results", [])), use_container_width=True, hide_index=True)

        st.markdown("")
        st.markdown('<div class="tl-card"><div class="tl-card-title">Load from Kaggle Dataset</div><div class="tl-card-sub">Import resumes from local Kaggle CSV/PDF folders and score them against the active job.</div></div>', unsafe_allow_html=True)

        status = _load_dataset_status_cached()
        csv_ok = bool(status.get("csv_available"))
        pdf_ok = bool(status.get("pdf_categories"))
        if not csv_ok and not pdf_ok:
            st.warning("No Kaggle dataset found. Place `Resume/Resume.csv` (and optional `Resume/data/` PDFs) in the workspace.")
            if status.get("csv_error"):
                st.caption(f"CSV load note: {status.get('csv_error')}")
        else:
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
            else:
                cat_labels = {c["category"]: f"{c['category']} ({c['count']})" for c in categories}
                category = st.selectbox("Kaggle category", options=list(cat_labels.keys()), format_func=lambda k: cat_labels[k])
                limit = st.slider("Number of resumes to import", min_value=5, max_value=50, value=10, step=5)
                st.caption("Resumes are parsed and scored against the active Job Description (keyword/semantic matching).")

                if st.button("Load & Score Resumes", type="primary", use_container_width=True):
                    if get_data_source_mode() != "kaggle":
                        st.warning("Switch Data Source Mode to 'Kaggle Dataset (CSV / Local PDFs)' from the sidebar to view Kaggle-loaded candidates in rankings.")
                    active_job = selected_job
                    if not active_job:
                        st.error("No active job available. Create/select a job first.")
                    else:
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


def main() -> None:
    init_state()
    ctx = render_sidebar()
    # Ensure selected job reflects current state after any sidebar refresh
    jobs = ctx["jobs"]
    selected_job = get_job_by_id(ctx.get("selected_job_id"), jobs)
    render_page(ctx["role"], selected_job)


if __name__ == "__main__":
    main()

