"""
Page 3: Candidate Profile & Interview Kit
"""

from __future__ import annotations

import os
import sys
from typing import Any

import plotly.graph_objects as go
import streamlit as st

_FRONTEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _FRONTEND_DIR not in sys.path:
    sys.path.insert(0, _FRONTEND_DIR)

from export_utils import generate_candidate_score_pdf, generate_interview_kit_pdf  # noqa: E402
from interview_generator import generate_interview_kit  # noqa: E402
# Import shared UI helpers
_utils_dir = os.path.join(_FRONTEND_DIR, 'utils')
if _utils_dir not in sys.path:
    sys.path.insert(0, _utils_dir)
from ui_helpers import (  # noqa: E402
    apply_stripe_theme,
    badge_html,
    candidate_label,
    get_job_by_id,
    init_state,
    metric_card,
    render_badges,
    render_question_card,
    render_sidebar,
    section_header,
    source_badge_for_candidate,
)

st.set_page_config(page_title="Candidate Profile & Interview Kit | TalentLens", page_icon="TL", layout="wide")
apply_stripe_theme()


def render_page(selected_job: dict[str, Any] | None, candidates: list[dict[str, Any]], mode: str) -> None:
    section_header("Candidate Profile & Interview Kit", "Review candidate fit and generate a tailored interview kit grounded in the job and resume.")
    if not selected_job:
        st.info("Select a job from the sidebar.")
        return
    if not candidates:
        st.info("No candidates available for this job yet. Load Kaggle resumes or upload resumes in 'Create Job & Upload'.")
        return

    candidate_ids = [c["candidate_id"] for c in candidates]
    default_id = st.session_state.get("selected_candidate_id")
    if default_id not in candidate_ids:
        default_id = candidate_ids[0]

    # Top selector row
    sel_col, hint_col = st.columns([1.4, 1])
    with sel_col:
        selected_id = st.selectbox(
            "Select candidate",
            options=candidate_ids,
            index=candidate_ids.index(default_id),
            format_func=lambda cid: candidate_label(next(c for c in candidates if c["candidate_id"] == cid)),
        )
        st.session_state["selected_candidate_id"] = selected_id
    with hint_col:
        st.markdown(
            """<div class="tl-card" style="margin-bottom:0;">
  <div class="tl-card-title">Tip</div>
  <div class="tl-card-sub" style="margin-bottom:0;">Use Rankings to shortlist candidates, then open this page to inspect details and generate interview questions.</div>
</div>""",
            unsafe_allow_html=True,
        )

    candidate = next(c for c in candidates if c["candidate_id"] == selected_id)

    top_left, top_right = st.columns([1.2, 1], gap="large")
    with top_left:
        st.markdown(f"### {candidate.get('name')}")
        source_label, source_kind = source_badge_for_candidate(candidate, mode)
        st.markdown(badge_html(f"Source: {source_label}", source_kind), unsafe_allow_html=True)
        if candidate.get("dataset_category_display") or candidate.get("dataset_category"):
            st.markdown(badge_html(f"Category: {candidate.get('dataset_category_display') or candidate.get('dataset_category')}", "gray"), unsafe_allow_html=True)

        st.markdown(
            f"**Candidate ID:** {candidate.get('candidate_id')}  \n"
            f"**Email:** {candidate.get('email', 'N/A')}  \n"
            f"**Location:** {candidate.get('location', 'N/A')}  \n"
            f"**Experience:** {candidate.get('years_experience', 'N/A')} years  \n"
            f"**Education:** {candidate.get('education_details') or candidate.get('education', 'N/A')}"
        )
        if candidate.get("parse_error"):
            st.markdown(badge_html(f"Unreadable resume: {candidate['parse_error']}", "red"), unsafe_allow_html=True)
        elif str(candidate.get("input_source", "")).startswith("ocr"):
            ocr = candidate.get("ocr") or {}
            conf = ocr.get("confidence")
            label = f"Text from OCR ({ocr.get('engine', 'ocr')}" + (f", {conf}% confidence)" if conf is not None else ")")
            st.markdown(badge_html(label, "amber"), unsafe_allow_html=True)
        if candidate.get("duplicate_flag"):
            ref = candidate.get("duplicate_of") or "another candidate"
            st.markdown(badge_html(f"Duplicate Warning: possible duplicate of {ref}", "amber"), unsafe_allow_html=True)

        st.markdown("#### Resume Summary (parsed/extracted)")
        st.write(candidate.get("resume_summary", "No summary available."))
        with st.expander("View extracted resume text (used for question generation)"):
            text = candidate.get("resume_text") or candidate.get("resume_summary") or ""
            st.text_area("Resume text", value=text[:8000], height=220, label_visibility="collapsed")

    with top_right:
        score = candidate.get("overall_score", 0)
        st.markdown(metric_card("Overall Match Score", f"{score}%", f"Rank #{candidate.get('rank', '-')} for {selected_job.get('title')}"), unsafe_allow_html=True)
        st.markdown("")
        pdf_bytes = generate_candidate_score_pdf(selected_job, candidate)
        st.download_button(
            "Download Candidate Score Report (PDF)",
            data=pdf_bytes,
            file_name=f"candidate_score_{candidate.get('candidate_id')}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )

        scores = candidate.get("section_scores", {}) or {}
        st.markdown("#### Score Snapshot")
        s1, s2, s3 = st.columns(3)
        s1.metric("Skills", f"{scores.get('skills', 0)}%")
        s2.metric("Experience", f"{scores.get('experience', 0)}%")
        s3.metric("Education", f"{scores.get('education', 0)}%")

    st.markdown("")
    st.markdown("#### Section-wise Score Breakdown")
    scores = candidate.get("section_scores", {}) or {}
    fig = go.Figure()
    categories = ["Skills", "Experience", "Education"]
    values = [scores.get("skills", 0), scores.get("experience", 0), scores.get("education", 0)]
    fig.add_trace(go.Bar(
        x=values,
        y=categories,
        orientation="h",
        marker_color=["#635BFF", "#00D4B6", "#8792A2"],
        text=[f"{v}%" for v in values],
        textposition="outside",
    ))
    fig.update_layout(
        xaxis=dict(range=[0, 100], title="Score (%)", gridcolor="#E3E8EE", zerolinecolor="#E3E8EE"),
        yaxis=dict(title=""),
        height=260,
        margin=dict(l=10, r=20, t=10, b=10),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#0A2540", family="Inter, sans-serif"),
    )
    st.plotly_chart(fig, use_container_width=True)

    s1, s2 = st.columns(2)
    with s1:
        st.markdown("#### Matched Skills")
        render_badges(candidate.get("matched_skills", []) or [], "green")
    with s2:
        st.markdown("#### Missing Skills / Skill-Gap Report")
        render_badges(candidate.get("missing_skills", []) or [], "red")

    st.markdown("#### Upskilling Recommendations")
    recs = candidate.get("upskilling_recommendations", []) or []
    if recs:
        for rec in recs:
            st.markdown(f"- {rec}")
    else:
        st.markdown(badge_html("No recommendations - strong fit", "green"), unsafe_allow_html=True)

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
            badge_html("Grounded in JD + skill gaps + projects", "blue")
            + badge_html("Includes evaluation key points", "gray"),
            unsafe_allow_html=True,
        )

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
            if not questions:
                st.info("No questions generated for this section.")
                continue
            for i, q in enumerate(questions, start=1):
                render_question_card(
                    q_num=i,
                    difficulty=q.get("difficulty", "Medium"),
                    focus=q.get("focus_area", "N/A"),
                    question_text=q.get("question", ""),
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


def main() -> None:
    init_state()
    ctx = render_sidebar()
    jobs = ctx["jobs"]
    selected_job = get_job_by_id(ctx.get("selected_job_id"), jobs)
    render_page(selected_job, ctx["candidates"], ctx["data_source_mode"])


if __name__ == "__main__":
    main()

