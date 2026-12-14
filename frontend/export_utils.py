"""
Export utilities for HR Dashboard & Interview Prep Assistant.

Provides:
- CSV export for candidate shortlist/rankings.
- PDF generation for:
  - Candidate score breakdown report
  - Interview kit
  - Bias/fairness report

Uses fpdf2 (package name `fpdf2`, import `from fpdf import FPDF`).
"""

from __future__ import annotations

from datetime import datetime
from io import BytesIO
from typing import Any

import pandas as pd
from fpdf import FPDF


def _safe_text(value: Any) -> str:
    """Convert value to a PDF-safe latin-1 string."""
    text = str(value) if value is not None else ""
    # Replace common unicode punctuation for FPDF core fonts.
    replacements = {
        "\u2013": "-",
        "\u2014": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2022": "-",
        "\u00a0": " ",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return text.encode("latin-1", "replace").decode("latin-1")


class _ReportPDF(FPDF):
    """Small FPDF wrapper with header/footer."""

    def __init__(self, title: str) -> None:
        super().__init__()
        self.report_title = title
        self.set_auto_page_break(auto=True, margin=15)

    def header(self) -> None:  # noqa: D401 (FPDF API)
        self.set_font("Helvetica", "B", 14)
        self.set_text_color(30, 41, 59)
        self.cell(0, 10, _safe_text(self.report_title), ln=1, align="L")
        self.set_draw_color(203, 213, 225)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(4)

    def footer(self) -> None:  # noqa: D401 (FPDF API)
        self.set_y(-15)
        self.set_font("Helvetica", "", 8)
        self.set_text_color(100, 116, 139)
        self.cell(0, 10, _safe_text(f"Generated {datetime.now().strftime('%Y-%m-%d %H:%M')} | Page {self.page_no()}"), align="C")


def _section_title(pdf: _ReportPDF, title: str) -> None:
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(15, 23, 42)
    pdf.set_fill_color(241, 245, 249)
    pdf.cell(0, 8, _safe_text(title), ln=1, fill=True)
    pdf.ln(1)


def _kv_line(pdf: _ReportPDF, label: str, value: Any) -> None:
    pdf.set_font("Helvetica", "B", 9)
    pdf.set_text_color(51, 65, 85)
    pdf.write(5, _safe_text(f"{label}: "))
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(30, 41, 59)
    pdf.write(5, _safe_text(value))
    pdf.ln(5)


def _write_bullet(pdf: _ReportPDF, text: str, indent: float = 10.0) -> None:
    pdf.set_x(indent)
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(30, 41, 59)
    pdf.multi_cell(0, 5, _safe_text(f"- {text}"))


def export_rankings_csv(candidates: list[dict[str, Any]]) -> bytes:
    """
    Export candidate rankings to CSV bytes.

    Args:
        candidates: List of candidate dicts.

    Returns:
        UTF-8 CSV bytes (BOM included for Excel compatibility).
    """
    rows: list[dict[str, Any]] = []
    for c in candidates:
        scores = c.get("section_scores", {}) or {}
        rows.append(
            {
                "Rank": c.get("rank"),
                "Candidate ID": c.get("candidate_id"),
                "Name": c.get("name"),
                "Email": c.get("email", ""),
                "Overall Score": c.get("overall_score"),
                "Skills Score": scores.get("skills"),
                "Experience Score": scores.get("experience"),
                "Education Score": scores.get("education"),
                "Years Experience": c.get("years_experience"),
                "Education": c.get("education", ""),
                "Matched Skills": ", ".join(c.get("matched_skills", []) or []),
                "Missing Skills": ", ".join(c.get("missing_skills", []) or []),
                "Duplicate Flag": "Yes" if c.get("duplicate_flag") else "No",
                "Duplicate Of": c.get("duplicate_of") or "",
                "Summary": c.get("resume_summary", ""),
            }
        )
    df = pd.DataFrame(rows)
    return ("\ufeff" + df.to_csv(index=False)).encode("utf-8")


def generate_candidate_score_pdf(job: dict[str, Any], candidate: dict[str, Any]) -> bytes:
    """
    Generate a candidate score breakdown PDF.

    Args:
        job: Job dict.
        candidate: Candidate dict with section_scores/matched/missing skills.

    Returns:
        PDF bytes.
    """
    pdf = _ReportPDF("Candidate Score Breakdown Report")
    pdf.add_page()

    _section_title(pdf, "Candidate & Job Details")
    _kv_line(pdf, "Candidate", f"{candidate.get('name', 'N/A')} ({candidate.get('candidate_id', 'N/A')})")
    _kv_line(pdf, "Email", candidate.get("email", "N/A"))
    _kv_line(pdf, "Location", candidate.get("location", "N/A"))
    _kv_line(pdf, "Job", f"{job.get('title', 'N/A')} ({job.get('job_id', 'N/A')})")
    _kv_line(pdf, "Experience", f"{candidate.get('years_experience', 'N/A')} years")
    _kv_line(pdf, "Education", candidate.get("education_details") or candidate.get("education", "N/A"))
    pdf.ln(2)

    _section_title(pdf, "Score Breakdown")
    scores = candidate.get("section_scores", {}) or {}
    for label, key in [("Overall Score", "overall_score"), ("Skills Score", None), ("Experience Score", None), ("Education Score", None)]:
        if key == "overall_score":
            _kv_line(pdf, label, f"{candidate.get('overall_score', 0)}/100 (Rank #{candidate.get('rank', '-')})")
    _kv_line(pdf, "Skills Score", f"{scores.get('skills', 0)}/100")
    _kv_line(pdf, "Experience Score", f"{scores.get('experience', 0)}/100")
    _kv_line(pdf, "Education Score", f"{scores.get('education', 0)}/100")
    pdf.ln(2)

    _section_title(pdf, "Matched Skills")
    matched = candidate.get("matched_skills", []) or []
    if matched:
        for skill in matched:
            _write_bullet(pdf, skill)
    else:
        _write_bullet(pdf, "No matched skills recorded.")
    pdf.ln(1)

    _section_title(pdf, "Missing Skills / Skill Gaps")
    missing = candidate.get("missing_skills", []) or []
    if missing:
        for skill in missing:
            _write_bullet(pdf, skill)
    else:
        _write_bullet(pdf, "No missing skills identified.")
    pdf.ln(1)

    _section_title(pdf, "Upskilling Recommendations")
    recs = candidate.get("upskilling_recommendations", []) or []
    if recs:
        for rec in recs:
            _write_bullet(pdf, rec)
    else:
        _write_bullet(pdf, "No recommendations available.")

    _section_title(pdf, "Resume Summary")
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(30, 41, 59)
    pdf.multi_cell(0, 5, _safe_text(candidate.get("resume_summary", "N/A")))

    out = pdf.output(dest="S")
    # fpdf2 returns bytes/bytearray in modern versions.
    return bytes(out) if isinstance(out, (bytes, bytearray)) else out.encode("latin-1")


def generate_interview_kit_pdf(job: dict[str, Any], candidate: dict[str, Any], interview_kit: dict[str, Any]) -> bytes:
    """
    Generate a formatted interview kit PDF.

    Args:
        job: Job dict.
        candidate: Candidate dict.
        interview_kit: Output from interview_generator.generate_interview_kit().

    Returns:
        PDF bytes.
    """
    pdf = _ReportPDF("Interview Kit")
    pdf.add_page()

    _section_title(pdf, "Interview Context")
    _kv_line(pdf, "Candidate", f"{candidate.get('name', 'N/A')} ({candidate.get('candidate_id', 'N/A')})")
    _kv_line(pdf, "Job Role", f"{job.get('title', 'N/A')} ({job.get('job_id', 'N/A')})")
    _kv_line(pdf, "Candidate Overall Score", f"{candidate.get('overall_score', 'N/A')}/100")
    _kv_line(pdf, "Generator Source", f"{interview_kit.get('source', 'N/A')} ({interview_kit.get('provider', 'N/A')})")
    _kv_line(pdf, "Generated At", interview_kit.get("generated_at", datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    _kv_line(pdf, "Matched Skills", ", ".join(candidate.get("matched_skills", []) or []) or "N/A")
    _kv_line(pdf, "Missing Skills", ", ".join(candidate.get("missing_skills", []) or []) or "None")
    pdf.ln(2)

    sections = interview_kit.get("sections", {}) or {}
    section_titles = [
        ("technical", "Technical Questions (Skill-Gap Focused)"),
        ("project_deep_dive", "Project Deep-Dive Questions"),
        ("behavioral", "Behavioural Questions"),
    ]

    q_num = 1
    for key, title in section_titles:
        _section_title(pdf, title)
        questions = sections.get(key, []) or []
        if not questions:
            _write_bullet(pdf, "No questions generated.")
            pdf.ln(1)
            continue
        for item in questions:
            pdf.set_font("Helvetica", "B", 9)
            pdf.set_text_color(15, 23, 42)
            pdf.multi_cell(0, 5, _safe_text(f"Q{q_num}. [{item.get('difficulty', 'Medium')}] {item.get('question', '')}"))
            pdf.set_font("Helvetica", "", 9)
            pdf.set_text_color(71, 85, 105)
            pdf.set_x(12)
            pdf.multi_cell(0, 5, _safe_text(f"Focus: {item.get('focus_area', 'N/A')}"))
            pdf.set_x(12)
            pdf.set_font("Helvetica", "I", 9)
            pdf.multi_cell(0, 5, _safe_text("Evaluation key points:"))
            for point in item.get("evaluation_key_points", []) or []:
                pdf.set_x(16)
                pdf.set_font("Helvetica", "", 9)
                pdf.multi_cell(0, 5, _safe_text(f"- {point}"))
            pdf.ln(1)
            q_num += 1

    out = pdf.output(dest="S")
    return bytes(out) if isinstance(out, (bytes, bytearray)) else out.encode("latin-1")


def generate_bias_report_pdf(job: dict[str, Any], report: dict[str, Any]) -> bytes:
    """
    Generate a bias/fairness report PDF.

    Args:
        job: Job dict.
        report: Bias report dict from api_client.get_bias_report().

    Returns:
        PDF bytes.
    """
    pdf = _ReportPDF("Bias Check & Fairness Report")
    pdf.add_page()

    _section_title(pdf, "Report Summary")
    _kv_line(pdf, "Job", f"{job.get('title', 'N/A')} ({job.get('job_id', 'N/A')})")
    _kv_line(pdf, "Generated At", report.get("generated_at", "N/A"))
    _kv_line(pdf, "Fairness Score", f"{report.get('fairness_score', 'N/A')} / 100")
    _kv_line(pdf, "Methodology", report.get("methodology", "N/A"))
    pdf.ln(1)
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(30, 41, 59)
    pdf.multi_cell(0, 5, _safe_text(f"Summary: {report.get('summary', 'N/A')}"))
    pdf.ln(2)

    _section_title(pdf, "Original vs Masked Ranking")
    rows = report.get("rows", []) or []
    if not rows:
        _write_bullet(pdf, "No candidate rows available.")
    else:
        # Table header
        pdf.set_font("Helvetica", "B", 8)
        pdf.set_fill_color(226, 232, 240)
        pdf.set_text_color(15, 23, 42)
        col_widths = [48, 18, 18, 16, 16, 74]
        headers = ["Candidate", "Orig", "Masked", "Shift", "Score", "Notes"]
        for w, h in zip(col_widths, headers):
            pdf.cell(w, 7, _safe_text(h), border=1, fill=True)
        pdf.ln()

        pdf.set_font("Helvetica", "", 8)
        for row in rows:
            values = [
                row.get("name", ""),
                row.get("original_rank", ""),
                row.get("masked_rank", ""),
                row.get("rank_shift", ""),
                row.get("overall_score", ""),
                row.get("notes", ""),
            ]
            # Compute row height based on notes length.
            note_lines = max(1, len(_safe_text(values[-1])) // 42 + 1)
            row_h = 5 * note_lines
            x = pdf.get_x()
            y = pdf.get_y()
            if y + row_h > 270:
                pdf.add_page()
                y = pdf.get_y()
                x = pdf.get_x()
            # Candidate
            pdf.set_xy(x, y)
            pdf.multi_cell(col_widths[0], 5, _safe_text(values[0]), border=1)
            y_after = pdf.get_y()
            actual_h = max(row_h, y_after - y)
            # Redraw first cell to full height if needed
            pdf.set_xy(x, y)
            pdf.cell(col_widths[0], actual_h, "", border=1)
            pdf.set_xy(x + 1, y + 1)
            pdf.multi_cell(col_widths[0] - 2, 4, _safe_text(values[0]))
            cur_x = x + col_widths[0]
            for w, val in zip(col_widths[1:], values[1:]):
                pdf.set_xy(cur_x, y)
                pdf.cell(w, actual_h, _safe_text(val), border=1)
                cur_x += w
            pdf.set_y(y + actual_h)

    out = pdf.output(dest="S")
    return bytes(out) if isinstance(out, (bytes, bytearray)) else out.encode("latin-1")
