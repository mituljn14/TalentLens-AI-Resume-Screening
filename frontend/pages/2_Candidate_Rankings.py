"""
Page 2: Candidate Rankings
"""

from __future__ import annotations

import os
import sys
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

_FRONTEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _FRONTEND_DIR not in sys.path:
    sys.path.insert(0, _FRONTEND_DIR)

from export_utils import export_rankings_csv  # noqa: E402
# Import shared UI helpers
_utils_dir = os.path.join(_FRONTEND_DIR, 'utils')
if _utils_dir not in sys.path:
    sys.path.insert(0, _utils_dir)
from ui_helpers import (  # noqa: E402
    apply_stripe_theme,
    badge_html,
    get_job_by_id,
    init_state,
    metric_card,
    render_sidebar,
    section_header,
    source_badge_for_candidate,
)

st.set_page_config(page_title="Candidate Rankings | TalentLens", page_icon="TL", layout="wide")
apply_stripe_theme()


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


def render_page(role: str, selected_job: dict[str, Any] | None, candidates: list[dict[str, Any]], mode: str) -> None:
    section_header("Candidate Rankings", "Compare candidates by fit score, skills, and experience for the selected job.")
    if not selected_job:
        st.info("Select a job from the sidebar to view candidate rankings.")
        return

    mode_label = {"mock": "Built-in Mock Data", "kaggle": "Kaggle Dataset / Local Files", "fastapi": "Live Team Backend/DB", "team": "Live Team Backend/DB"}.get(mode, mode)
    st.caption(f"Role: **{role}** | Job: **{selected_job.get('title')}** ({selected_job.get('job_id')}) | Data source: **{mode_label}**")

    total = len(candidates)
    avg_score = round(sum(float(c.get("overall_score", 0) or 0) for c in candidates) / total, 1) if total else 0.0
    shortlisted = sum(1 for c in candidates if float(c.get("overall_score", 0) or 0) > 75)
    duplicates = sum(1 for c in candidates if c.get("duplicate_flag"))

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(metric_card("Total Applicants", str(total), "All resumes for this job"), unsafe_allow_html=True)
    c2.markdown(metric_card("Average Match Score", f"{avg_score}%", "Across all candidates"), unsafe_allow_html=True)
    c3.markdown(metric_card("Shortlisted (>75%)", str(shortlisted), "Recommended for next round"), unsafe_allow_html=True)
    c4.markdown(metric_card("Duplicates Flagged", str(duplicates), "Potential duplicate resumes"), unsafe_allow_html=True)

    st.markdown("")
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

    # Chart
    chart_col, table_col = st.columns([1.05, 1.45], gap="large")
    with chart_col:
        st.markdown("#### Score Comparison")
        if filtered:
            chart_df = pd.DataFrame(
                [
                    {
                        "Candidate": c.get("name", "Unknown"),
                        "Overall Score": float(c.get("overall_score", 0) or 0),
                        "Skills": float((c.get("section_scores") or {}).get("skills", 0) or 0),
                        "Experience": float((c.get("section_scores") or {}).get("experience", 0) or 0),
                        "Education": float((c.get("section_scores") or {}).get("education", 0) or 0),
                        "Rank": c.get("rank", 999),
                    }
                    for c in sorted(filtered, key=lambda x: x.get("rank", 999))[:10]
                ]
            )
            fig = go.Figure()
            fig.add_trace(go.Bar(name="Overall", x=chart_df["Candidate"], y=chart_df["Overall Score"], marker_color="#635BFF"))
            fig.add_trace(go.Bar(name="Skills", x=chart_df["Candidate"], y=chart_df["Skills"], marker_color="#00D4B6"))
            fig.add_trace(go.Bar(name="Experience", x=chart_df["Candidate"], y=chart_df["Experience"], marker_color="#8792A2"))
            fig.update_layout(
                barmode="group",
                height=360,
                margin=dict(l=10, r=10, t=10, b=10),
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FFFFFF",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                yaxis=dict(title="Score (%)", range=[0, 100], gridcolor="#E3E8EE", zerolinecolor="#E3E8EE"),
                xaxis=dict(title="", gridcolor="#E3E8EE"),
                font=dict(color="#0A2540", family="Inter, sans-serif"),
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No candidates match the current filters.")

    with table_col:
        st.markdown("#### Ranked Candidate Table")
        rows = []
        for c in filtered:
            scores = c.get("section_scores", {}) or {}
            source_label, _ = source_badge_for_candidate(c, mode)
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

    # Duplicate warning badges
    dupes = [c for c in filtered if c.get("duplicate_flag")]
    if dupes:
        st.markdown("#### Duplicate Warning Badges")
        st.markdown(
            " ".join(
                badge_html(f"{c.get('name')} - Duplicate" + (f" of {c.get('duplicate_of')}" if c.get('duplicate_of') else ""), "amber")
                for c in dupes
            ),
            unsafe_allow_html=True,
        )

    st.markdown("")
    action_col, pick_col = st.columns([1, 1.2])
    with action_col:
        csv_bytes = export_rankings_csv(filtered)
        st.download_button(
            "Export Shortlist to CSV",
            data=csv_bytes,
            file_name=f"candidate_rankings_{selected_job.get('job_id','job')}.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with pick_col:
        if filtered:
            options = [c["candidate_id"] for c in filtered]
            labels = {c["candidate_id"]: f"#{c.get('rank','-')} {c.get('name','Unknown')} ({c.get('overall_score',0)}%)" for c in filtered}
            selected = st.selectbox("Inspect candidate in Profile page", options=options, format_func=lambda cid: labels.get(cid, cid))
            if st.button("Open Candidate Profile", use_container_width=True):
                st.session_state["selected_candidate_id"] = selected
                st.switch_page("pages/3_Candidate_Profile_and_Interview_Kit.py")


def main() -> None:
    init_state()
    ctx = render_sidebar()
    jobs = ctx["jobs"]
    selected_job = get_job_by_id(ctx.get("selected_job_id"), jobs)
    render_page(ctx["role"], selected_job, ctx["candidates"], ctx["data_source_mode"])


if __name__ == "__main__":
    main()

