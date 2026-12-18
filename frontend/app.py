"""
TalentLens - HR Dashboard & Interview Prep Assistant (Home / Overview)

Run:
    streamlit run frontend/app.py
"""

from __future__ import annotations

import os
import sys
from typing import Any

import plotly.graph_objects as go
import streamlit as st

# Ensure frontend/ is importable when run as `streamlit run frontend/app.py`
_FRONTEND_DIR = os.path.dirname(os.path.abspath(__file__))
if _FRONTEND_DIR not in sys.path:
    sys.path.insert(0, _FRONTEND_DIR)

# Import shared UI helpers
_utils_dir = os.path.join(_FRONTEND_DIR, "utils")
if _utils_dir not in sys.path:
    sys.path.insert(0, _utils_dir)
from ui_helpers import (  # noqa: E402
    apply_stripe_theme,
    init_state,
    metric_card,
    page_intro,
    render_sidebar,
    section_header,
)

st.set_page_config(
    page_title="TalentLens | HR Dashboard",
    page_icon="TL",
    layout="wide",
    initial_sidebar_state="expanded",
)
apply_stripe_theme()


def _score_band(score: float) -> str:
    if score >= 75:
        return "Strong"
    if score >= 50:
        return "Moderate"
    return "Low"


def _compute_kpis(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(candidates)
    scores = [float(c.get("overall_score", 0) or 0) for c in candidates]
    avg_score = round(sum(scores) / total, 1) if total else 0.0
    shortlisted = sum(1 for s in scores if s >= 75)
    strong = sum(1 for s in scores if s >= 75)
    moderate = sum(1 for s in scores if 50 <= s < 75)
    low = sum(1 for s in scores if s < 50)
    return {
        "total": total,
        "avg_score": avg_score,
        "shortlisted": shortlisted,
        "strong": strong,
        "moderate": moderate,
        "low": low,
    }


def _render_score_distribution(candidates: list[dict[str, Any]]) -> None:
    buckets = {"Strong (75-100)": 0, "Moderate (50-74)": 0, "Low (0-49)": 0}
    for c in candidates:
        score = float(c.get("overall_score", 0) or 0)
        if score >= 75:
            buckets["Strong (75-100)"] += 1
        elif score >= 50:
            buckets["Moderate (50-74)"] += 1
        else:
            buckets["Low (0-49)"] += 1

    fig = go.Figure(
        data=[
            go.Bar(
                x=list(buckets.keys()),
                y=list(buckets.values()),
                marker_color=["#00D4B6", "#635BFF", "#8792A2"],
                text=list(buckets.values()),
                textposition="outside",
            )
        ]
    )
    fig.update_layout(
        height=300,
        margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        yaxis=dict(title="Candidates", gridcolor="#E3E8EE", zerolinecolor="#E3E8EE", rangemode="tozero"),
        xaxis=dict(title="", gridcolor="#E3E8EE"),
        font=dict(color="#0A2540", family="Inter, sans-serif"),
    )
    st.plotly_chart(fig, use_container_width=True)


def _render_top_candidates(candidates: list[dict[str, Any]]) -> None:
    top = sorted(candidates, key=lambda c: (c.get("rank", 9999), -float(c.get("overall_score", 0) or 0)))[:5]
    if not top:
        st.info("No candidates available yet for the selected job.")
        return
    rows = []
    for c in top:
        rows.append(
            {
                "Rank": c.get("rank", "-"),
                "Candidate": c.get("name", "Unknown"),
                "Overall Score": round(float(c.get("overall_score", 0) or 0), 1),
                "Matched Skills": len(c.get("matched_skills", []) or []),
                "Missing Skills": len(c.get("missing_skills", []) or []),
                "Band": _score_band(float(c.get("overall_score", 0) or 0)),
            }
        )
    st.dataframe(rows, use_container_width=True, hide_index=True)


def main() -> None:
    init_state()

    ctx = render_sidebar()
    role = ctx["role"]
    jobs = ctx["jobs"]
    selected_job = ctx["selected_job"]
    candidates = ctx["candidates"]
    mode = ctx["data_source_mode"]

    mode_label = {
        "mock": "Built-in Mock Data",
        "kaggle": "Kaggle Dataset / Local Files",
        "team": "Live Team Backend/DB",
        "fastapi": "Live Team Backend/DB",
    }.get(mode, mode)

    page_intro(
        "TalentLens HR Dashboard",
        "Screen resumes, rank candidates, generate tailored interview kits, and run fairness checks in one clean workflow.",
        badges=["Light SaaS UI", "Multi-page Workspace", "Role-aware Views"],
    )

    # Context bar
    c1, c2, c3, c4 = st.columns([1.2, 1.2, 1.2, 1.4])
    with c1:
        st.markdown(metric_card("Role", role, "Active workspace role"), unsafe_allow_html=True)
    with c2:
        st.markdown(metric_card("Data Source", {"mock": "Mock", "kaggle": "Kaggle", "team": "Live DB", "fastapi": "Live DB"}.get(mode, mode), mode_label), unsafe_allow_html=True)
    with c3:
        st.markdown(metric_card("Active Jobs", str(len(jobs)), "Available in current mode"), unsafe_allow_html=True)
    with c4:
        job_name = (selected_job or {}).get("title", "No job selected")
        job_id = (selected_job or {}).get("job_id", "—")
        st.markdown(metric_card("Active Job", job_name[:28] + ("..." if len(job_name) > 28 else ""), f"ID: {job_id}"), unsafe_allow_html=True)

    st.markdown("")

    # KPIs
    section_header("Overview", "Key hiring metrics for the selected job posting.")
    kpis = _compute_kpis(candidates)
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(metric_card("Total Jobs", str(len(jobs)), "Jobs available in current mode"), unsafe_allow_html=True)
    with k2:
        st.markdown(metric_card("Candidates Screened", str(kpis["total"]), "Candidates in active job pipeline"), unsafe_allow_html=True)
    with k3:
        st.markdown(metric_card("Shortlisted", str(kpis["shortlisted"]), "Score >= 75% (recommended)"), unsafe_allow_html=True)
    with k4:
        st.markdown(metric_card("Avg Match Score", f"{kpis['avg_score']}%", "Average overall score"), unsafe_allow_html=True)

    st.markdown("")
    left, right = st.columns([1.05, 1.45])
    with left:
        section_header("Score Distribution", "Candidate quality breakdown for the active job.")
        if candidates:
            _render_score_distribution(candidates)
        else:
            st.info("No candidate data to chart yet. Create/select a job and load resumes.")
    with right:
        section_header("Top Candidates", "Highest-ranked candidates at a glance.")
        _render_top_candidates(candidates)

    st.markdown("")
    section_header("Quick Actions", "Jump to the workflow step you need.")
    a1, a2, a3 = st.columns(3)
    with a1:
        st.markdown(
            """<div class="tl-card">
  <div class="tl-card-title">1. Create Job & Upload</div>
  <div class="tl-card-sub">Create a job posting, paste/generate a JD, and upload or load resumes.</div>
</div>""",
            unsafe_allow_html=True,
        )
        st.page_link("pages/1_Create_Job_and_Upload.py", label="Open Create Job & Upload", icon=":material/add_circle:")
    with a2:
        st.markdown(
            """<div class="tl-card">
  <div class="tl-card-title">2. Candidate Rankings</div>
  <div class="tl-card-sub">Review ranked candidates, filter by score/skills, and compare fit visually.</div>
</div>""",
            unsafe_allow_html=True,
        )
        st.page_link("pages/2_Candidate_Rankings.py", label="Open Candidate Rankings", icon=":material/leaderboard:")
    with a3:
        st.markdown(
            """<div class="tl-card">
  <div class="tl-card-title">3. Profile & Interview Kit</div>
  <div class="tl-card-sub">Inspect candidate details and generate a tailored interview kit with scoring points.</div>
</div>""",
            unsafe_allow_html=True,
        )
        st.page_link("pages/3_Candidate_Profile_and_Interview_Kit.py", label="Open Candidate Profile", icon=":material/person_search:")

    b1, b2 = st.columns([1, 2])
    with b1:
        st.markdown(
            """<div class="tl-card">
  <div class="tl-card-title">4. Bias Check & Fairness</div>
  <div class="tl-card-sub">Run identity-masked ranking checks and export a fairness report.</div>
</div>""",
            unsafe_allow_html=True,
        )
        st.page_link("pages/4_Bias_Check_and_Fairness_Report.py", label="Open Bias Check & Fairness", icon=":material/balance:")
    with b2:
        st.markdown(
            f"""<div class="tl-card">
  <div class="tl-card-title">Workspace Status</div>
  <div class="tl-card-sub">Current selection is ready for review and demo.</div>
  <div class="tl-note"><strong>Role:</strong> {role}<br/>
  <strong>Data source:</strong> {mode_label}<br/>
  <strong>Selected job:</strong> {(selected_job or {}).get('title', 'None')}<br/>
  <strong>Candidates loaded:</strong> {len(candidates)}</div>
</div>""",
            unsafe_allow_html=True,
        )

    st.caption("TalentLens AI Resume Screening | Streamlit multipage dashboard")


if __name__ == "__main__":
    main()


