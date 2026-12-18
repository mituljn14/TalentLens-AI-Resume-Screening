"""
Page 4: Bias Check & Fairness Report
"""

from __future__ import annotations

import os
import sys
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

_FRONTEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _FRONTEND_DIR not in sys.path:
    sys.path.insert(0, _FRONTEND_DIR)

from api_client import APIClientError, get_bias_report  # noqa: E402
from export_utils import generate_bias_report_pdf  # noqa: E402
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

st.set_page_config(page_title="Bias Check & Fairness Report | TalentLens", page_icon="TL", layout="wide")
apply_stripe_theme()


def _rank_shift_display(shift: Any) -> str:
    try:
        val = int(shift)
    except Exception:
        return str(shift)
    return f"+{val}" if val > 0 else str(val)


def render_page(selected_job: dict[str, Any] | None, candidates: list[dict[str, Any]]) -> None:
    section_header("Bias Check & Fairness Report", "Run an identity-masked comparison to detect rank shifts when personal identifiers are hidden.")
    if not selected_job:
        st.info("Select a job from the sidebar.")
        return

    st.caption(f"Active job: **{selected_job.get('title')}** ({selected_job.get('job_id')})")
    if candidates:
        st.caption(f"Active candidate pool: **{len(candidates)}** candidates (includes Kaggle dataset / uploaded candidates when selected).")
    else:
        st.warning("No candidates loaded for this job yet. Load a dataset or upload resumes first.")

    run_col, info_col = st.columns([1, 2])
    with run_col:
        if st.button("Run Identity-Masked Bias Check", type="primary", use_container_width=True):
            with st.spinner("Running identity-masked ranking comparison..."):
                try:
                    report = get_bias_report(selected_job["job_id"])
                    st.session_state["bias_reports"][selected_job["job_id"]] = report
                    st.success("Bias check completed.")
                except APIClientError as exc:
                    st.error("Backend request failed while generating bias report.")
                    st.caption(str(exc))
    with info_col:
        st.markdown(
            """<div class="tl-card" style="margin-bottom:0;">
  <div class="tl-card-title">What this checks</div>
  <div class="tl-card-sub" style="margin-bottom:0;">Compares original ranking vs. masked ranking (identity attributes hidden) to surface potential rank instability.</div>
</div>""",
            unsafe_allow_html=True,
        )

    report = st.session_state["bias_reports"].get(selected_job["job_id"])
    if not report:
        st.info("No bias report generated yet. Click the button above to run the check.")
        return

    rows = report.get("rows", []) or []
    total = len(rows)
    changed = sum(1 for r in rows if int(r.get("rank_shift", 0) or 0) != 0)
    avg_abs_shift = round(sum(abs(int(r.get("rank_shift", 0) or 0)) for r in rows) / total, 2) if total else 0.0

    m1, m2, m3, m4 = st.columns(4)
    m1.markdown(metric_card("Fairness Score", f"{report.get('fairness_score', 0)} / 100", "Higher is better"), unsafe_allow_html=True)
    m2.markdown(metric_card("Candidates Compared", str(total), "Original vs masked ranking"), unsafe_allow_html=True)
    m3.markdown(metric_card("Rank Changes", str(changed), "Candidates with rank shift"), unsafe_allow_html=True)
    m4.markdown(metric_card("Avg Abs. Rank Shift", str(avg_abs_shift), "Lower indicates more stability"), unsafe_allow_html=True)

    st.markdown("")
    chart_col, summary_col = st.columns([1.2, 1], gap="large")
    with chart_col:
        st.markdown("#### Rank Shift Visualization")
        if rows:
            plot_df = pd.DataFrame(rows)
            plot_df["rank_shift_num"] = pd.to_numeric(plot_df.get("rank_shift", 0), errors="coerce").fillna(0)
            plot_df["label"] = plot_df.get("name", plot_df.get("candidate_id", "Candidate"))
            colors = ["#00D4B6" if v > 0 else "#E25950" if v < 0 else "#8792A2" for v in plot_df["rank_shift_num"]]
            fig = go.Figure(
                go.Bar(
                    x=plot_df["label"],
                    y=plot_df["rank_shift_num"],
                    marker_color=colors,
                    text=[_rank_shift_display(v) for v in plot_df["rank_shift_num"]],
                    textposition="outside",
                )
            )
            fig.update_layout(
                height=320,
                margin=dict(l=10, r=10, t=10, b=10),
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FFFFFF",
                yaxis=dict(title="Rank Shift (+ moved up after masking)", gridcolor="#E3E8EE", zerolinecolor="#CBD5E1"),
                xaxis=dict(title="", gridcolor="#E3E8EE"),
                font=dict(color="#0A2540", family="Inter, sans-serif"),
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No rows to visualize.")
    with summary_col:
        st.markdown("#### Fairness Summary")
        st.markdown(
            f"""<div class="tl-card">
  <div class="tl-card-title">Methodology</div>
  <div class="tl-card-sub" style="margin-bottom:0.75rem;">{report.get('methodology', 'N/A')}</div>
  <div class="tl-card-title">Result</div>
  <div class="tl-note" style="font-size:0.9rem; color:#334155 !important;">{report.get('summary', 'N/A')}</div>
</div>""",
            unsafe_allow_html=True,
        )

    st.markdown("#### Original vs Masked Ranking")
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

    def _style_shift(val: str) -> str:
        try:
            n = int(str(val).replace("+", ""))
        except Exception:
            return ""
        if n > 0:
            return "color: #166534; font-weight: 700; background-color: #DCFCE7;"
        if n < 0:
            return "color: #991B1B; font-weight: 700; background-color: #FEE2E2;"
        return "color: #334155;"

    if not df.empty:
        styled = df.style.map(_style_shift, subset=["Rank Shift"])
        st.dataframe(styled, use_container_width=True, hide_index=True)
    else:
        st.info("No rows in bias report for this job.")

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
    init_state()
    ctx = render_sidebar()
    jobs = ctx["jobs"]
    selected_job = get_job_by_id(ctx.get("selected_job_id"), jobs)
    render_page(selected_job, ctx["candidates"])


if __name__ == "__main__":
    main()

